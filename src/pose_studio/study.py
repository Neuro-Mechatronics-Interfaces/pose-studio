"""Build a separate offline hand study archive from two MaViS recordings."""

import argparse
import json
from pathlib import Path

import numpy as np

from .causal_bend import BendDecoder, bends_deg, trailing_features
from .study_hand import EDGES, HandScale, complete_hand, train_gaps


def _recording(folder, entry, ports):
    with np.load(folder / entry["poses"], allow_pickle=False) as z:
        data = {key: z[key] for key in ("sdk", "times", "xyz", "used")}
        xyz, used = data["xyz"], data["used"]
        if (xyz.shape != (len(data["times"]), 21, 3) or used.ndim != 3
                or used.shape[::2] != xyz.shape[:2] or used.dtype != bool):
            raise ValueError("Invalid hand landmarks or camera membership")
        visible = np.isfinite(xyz).all(-1)
        if np.any(visible & (used.sum(1) < 2)):
            raise ValueError("Optical positions require multiview support")
        if "subjects" in z:
            subjects = z["subjects"]
            if subjects.shape != data["times"].shape or len(np.unique(subjects[visible.any(1)])) > 1:
                raise ValueError("Calibrate one tracked subject at a time")
    t = data["times"]
    if data["sdk"].shape != t.shape or len(np.unique(data["sdk"])) != len(t):
        raise ValueError("Expected one distinct SDK frame ID per sample")
    if ports:
        info = entry["emg"]
        anchors = np.asarray(info["anchors_s"], float)
        if (anchors.ndim != 2 or anchors.shape[1] != 2 or len(anchors) < 2
                or not np.isfinite(anchors).all() or (np.diff(anchors, axis=0) <= 0).any()):
            raise ValueError("Need increasing EMG and optical clock anchors")
        clock = np.polyfit(*anchors.T, 1)
        with np.load(folder / info["file"], allow_pickle=False) as e:
            names = e["channels"]
            if names.ndim != 1 or e["rms_uv"].shape != (len(e["time_s"]), len(names)):
                raise ValueError("RMS and channel identities disagree")
            available = np.array([s.partition("-")[0] for s in names])
            if not set(ports).issubset(available):
                raise ValueError("Unknown recording port")
            use = np.isin(available, ports)
            # Drop envelopes whose declared acquisition windows start before
            # the first sync event, including those used by lagged features.
            window_ms = float(info.get("window_ms", 0.))
            if not np.isfinite(window_ms) or window_ms < 0:
                raise ValueError("Invalid EMG window duration")
            times = np.polyval(clock, e["time_s"])
            rms = e["rms_uv"][:, use].astype(float)
            rms[times - window_ms*.001*clock[0] < anchors[0, 1]] = np.nan
            features = trailing_features(times, rms, t)
            features[t > anchors[-1, 1]] = np.nan
            data.update(features=features, channels=names[use], clock=clock)
    return data


def build(manifest, train, test, *, camera_fit=None, ports=()):
    manifest = Path(manifest)
    folder = manifest.parent
    takes = json.loads(manifest.read_text(encoding="utf-8-sig"))["takes"]
    if min(train, test) < 0 or max(train, test) >= len(takes):
        raise ValueError("Invalid take index")
    a, b = takes[train], takes[test]
    if (not a.get("videos") or not b.get("videos")
            or {Path(p).name for p in a["videos"]} & {Path(p).name for p in b["videos"]}
            or (folder / a["poses"]).resolve() == (folder / b["poses"]).resolve()
            or (ports and (folder / a["emg"]["file"]).resolve() == (folder / b["emg"]["file"]).resolve())):
        raise ValueError("Choose distinct recordings, never two versions of one recording")
    if not a.get("side") or a["side"] != b.get("side"):
        raise ValueError("Need the same hand side")
    ref = _recording(folder, a, ports)
    target = _recording(folder, b, ports)
    fit = None
    if camera_fit is not None:
        with np.load(camera_fit, allow_pickle=False) as archive:
            fit = archive["estimate"]
            if not np.array_equal(archive["sdk"], target["sdk"]):
                raise ValueError("Camera fit frame IDs do not match")
            if np.any(np.isfinite(fit).all(-1) & np.isfinite(target["xyz"]).all(-1)):
                raise ValueError("Camera fit overlaps observed points")
    models = train_gaps(ref["xyz"], ref["times"])
    scale = HandScale.fit(target["xyz"], target["used"])
    result = complete_hand(target["xyz"], target["times"], models, scale, camera_fit_m=fit)
    out = dict(train_index=train, test_index=test, sdk=target["sdk"], seconds=target["times"],
               xyz_m=result.xyz_m, source=result.source, gap_frames=result.gap_frames,
               conflict=result.conflict, edges=EDGES, length_m=scale.length_m,
               mad_m=scale.mad_m, samples=scale.samples, min_views=scale.min_views,
               source_labels=["missing", "optical", "camera_fit", "interpolated"])
    if ports:
        decoder = BendDecoder.fit(ref["features"], bends_deg(ref["xyz"]), ref["channels"])
        pred = decoder.predict(target["features"], target["channels"])
        out.update(bend_emg_deg=pred.clip(0, 180), bend_optical_deg=bends_deg(target["xyz"]),
                   channels=target["channels"], clock=target["clock"], training_samples=decoder.samples)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--train", type=int, required=True)
    parser.add_argument("--test", type=int, required=True)
    parser.add_argument("--camera-fit", type=Path)
    parser.add_argument("--port", action="append", default=[], help="Recording port for experimental EMG estimates")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new output path")
    result = build(args.manifest, args.train, args.test, camera_fit=args.camera_fit, ports=args.port)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **result)
    src = result["source"]
    print("Complete frames by cumulative source", [int(((src > 0) & (src <= i)).all(1).sum())
                                                  for i in (1, 2, 3)])


if __name__ == "__main__":
    main()
