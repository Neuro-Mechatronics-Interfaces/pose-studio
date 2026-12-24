"""Compare motion-aware interpolation with archived, opposite-take MaViS predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from pose_studio import gap_motion


def load(path, hashes):
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


def predict(model, points, times, z):
    """Accept only complete, ordered, non-overlapping blocks at one duration."""
    n = model.frames
    at, left, right = (z[k] for k in ("at", "left", "right"))
    if any(a.ndim != 1 or a.dtype.kind not in "iu" or len(a) != len(at)
           for a in (at, left, right)) or not len(at) or len(at) % n:
        raise ValueError("Invalid blackout indices")
    starts = left[::n]
    if (starts.min() < 8 or starts.max() + n + 9 >= len(points)
            or np.any(np.diff(starts.astype(float)) < n + 1)
            or not np.array_equal(left, np.repeat(starts, n))
            or not np.array_equal(right, left + n + 1)
            or not np.array_equal(at.reshape(-1, n), starts[:, None] + np.arange(1, n + 1))):
        raise ValueError("Invalid blackout windows")
    np.testing.assert_allclose(times[at], z["seconds"], atol=1e-8, rtol=0)
    if list(z["methods"]) != ["linear", "geometry", "assisted", "shifted"] or not z["trained"].all():
        raise ValueError("Need all four trained MaViS methods")
    motion = np.concatenate([
        model.predict(points[i-8:i+1], points[i+n+1:i+n+10], times[i-8:i+n+10])
        for i in starts
    ])
    saved = z["predicted_m"].astype(float)
    if saved.shape != (len(at), 21, 4, 3):
        raise ValueError("Invalid baseline dimensions")
    _, geometry, current, shifted = saved.transpose(2, 0, 1, 3)
    # Retain exactly the original MaViS residual, including amplitude and masks.
    estimates = dict(geometry=geometry, current=current, motion=motion,
                     motion_emg=motion + (current - geometry),
                     motion_shifted=motion + (shifted - geometry))
    for value in estimates.values():
        np.testing.assert_array_equal(np.isfinite(value), np.isfinite(current))
    return estimates


def interval(gain, blocks):
    """Paired descriptive interval for the sample-weighted mean change."""
    _, ids = np.unique(blocks, return_inverse=True)
    sums = np.bincount(ids, weights=np.nansum(gain, axis=1))
    counts = np.bincount(ids, weights=np.isfinite(gain).sum(axis=1))
    rng = np.random.default_rng(17)
    draws = rng.integers(len(sums), size=(5000, len(sums)))
    denom = counts[draws].sum(1)
    return np.percentile(sums[draws].sum(1)[denom > 0] / denom[denom > 0], [2.5, 97.5])


def score(estimates, reference, blocks, frames):
    errors = {}
    row = {}
    for key, prediction in estimates.items():
        diff = (prediction - reference) * 1000
        tips = diff[:, 4::4]
        err = np.linalg.norm(tips, axis=-1)
        if not np.isfinite(err).any():
            raise ValueError("No scorable fingertips")
        errors[key] = err
        row[key + "_mm"] = np.nanmean(err)
        row[key + "_p95_mm"] = np.nanpercentile(err, 95)
        row[key + "_hand_mm"] = np.nanmean(np.linalg.norm(diff, axis=-1))
        if frames > 1:
            step = np.diff(tips.reshape(-1, frames, 5, 3), axis=1)
            row[key + "_step_mm"] = np.nanmean(np.linalg.norm(step, axis=-1))
    row["tip_samples"] = np.isfinite(errors["current"]).sum()
    for key, other in (("gain", "current"), ("emg_gain", "motion")):
        delta = errors[other] - errors["motion_emg"]
        row[key + "_mm"] = np.nanmean(delta)
        row[key + "_lo"], row[key + "_hi"] = interval(delta, blocks)
    return row


def run(args):
    a, b = args.takes
    if a == b or len(set(args.gaps)) != len(args.gaps) or min(args.gaps) < 1:
        raise ValueError("Need distinct takes and unique positive durations")
    hashes, rows = {}, []
    tracks = {}
    for i in (a, b):
        folder = args.baseline / f"take-{i}"
        track = args.tracks / f"take-{i}"
        for path in (folder, track):
            if list(path.glob("gap-*-fold-[1-9]*.npz")):
                raise ValueError("Use transfer archives, not within-recording folds")
        tracks[i] = load(track / "track.npz", hashes)
    if np.array_equal(tracks[a]["points_m"], tracks[b]["points_m"], equal_nan=True):
        raise ValueError("Duplicate recording")
    args.output.mkdir(parents=True, exist_ok=False)
    for source, test in ((a, b), (b, a)):
        src, dst = tracks[source], tracks[test]
        points, times = dst["points_m"], dst["times"]
        for n in args.gaps:
            path = Path(f"take-{test}") / f"gap-{n}-fold-0.npz"
            z = load(args.baseline / path, hashes)
            original = load(args.tracks / path, hashes)
            for key in ("at", "left", "right"):
                np.testing.assert_array_equal(z[key], original[key])
            model = gap_motion.GapMotion.fit(src["points_m"], src["times"], n)
            estimates = predict(model, points, times, z)
            np.testing.assert_allclose(estimates["current"], original["current_m"], rtol=1e-6)
            reference = points[z["at"]]
            np.testing.assert_allclose(reference, z["reference_m"], rtol=1e-6)
            blocks = np.floor((times[z["left"]] - times[0]) / 5)
            row = score(estimates, reference, blocks, n)
            rows.append(dict(source=source, test=test, frames=n, windows=len(blocks)//n, **row))
            np.savez_compressed(args.output / f"take-{test}-gap-{n}.npz", at=z["at"],
                                motion_m=estimates["motion"], motion_emg_m=estimates["motion_emg"])
            print(test, n, round(row["current_mm"], 3), round(row["motion_emg_mm"], 3), flush=True)
    with (args.output / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for name in (__file__, gap_motion.__file__):
        hashes[str(name)] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    (args.output / "provenance.json").write_text(json.dumps(
        dict(sha256=hashes, numpy=np.__version__, takes=args.takes, frames=args.gaps,
             bootstrap=dict(block_seconds=5, seed=17, draws=5000)), indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path, help="MyoHand --transfer output")
    parser.add_argument("baseline", type=Path, help="MaViS --transfer output for the same pair")
    parser.add_argument("output", type=Path, help="Fresh external Results directory")
    parser.add_argument("--takes", type=int, nargs=2, required=True)
    parser.add_argument("--gaps", type=int, nargs="+", default=[3, 8, 15, 24, 50])
    run(parser.parse_args())
