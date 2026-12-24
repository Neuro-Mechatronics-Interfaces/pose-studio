"""Prepare a local synchronized atlas take from the Session 9 review exports."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from anatomy_muscle_build import enc, write


def observed_bends(hand, estimated):
    """Unsigned optical bend in degrees. Reject reconstructed points and collapsed segments."""
    tracks = {}
    for i, digit in enumerate(("Thumb", "Index", "Middle", "Ring", "Little")):
        for offset, joint in ((1, "MCP" if i == 0 else "PIP"), (2, "IP" if i == 0 else "DIP")):
            start = 1 + 4*i + offset - 1
            pts = hand[:, start:start+3]
            u, v = np.diff(pts, axis=1).transpose(1, 0, 2)
            sizes = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1)
            valid = (np.isfinite(pts).all(axis=(1,2)) & (sizes > 1e-10)
                     & ~estimated[:, start:start+3].any(axis=1))
            angle = np.full(len(pts), np.nan)
            angle[valid] = np.rad2deg(np.arccos(np.clip(
                (u[valid]*v[valid]).sum(1)/sizes[valid], -1, 1)))
            tracks[digit+" "+joint] = enc(angle)
    return tracks


def prepare(folder, replay, atlas_path):
    def read(name):
        with gzip.open(folder / ("session09-"+name+".json.gz"), "rt", encoding="utf8") as f:
            return json.load(f)

    atlas = json.loads(gzip.decompress(atlas_path.read_bytes()))
    rot, surface, evidence = map(read, ("atlas-motion", "forearm-surface", "review-evidence"))
    times = np.array(rot["times"])
    n = len(times)
    if (n < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or len(rot["quality"]) != n or not np.isclose(times[0], 0)):
        raise ValueError("Invalid motion clock")
    for joint in atlas["joints"]:
        q = np.frombuffer(base64.b64decode(rot["rotations"][joint["name"]]), "<f4").reshape(n, 4)
        if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5):
            raise ValueError("Expected normalized xyzw quaternions")
    with (np.load(replay / "session-09-full-sleeve.npz", allow_pickle=False) as s,
          np.load(replay / "session-09-full-playback.npz", allow_pickle=False) as arm):
        for source in (s, arm):
            np.testing.assert_allclose(source["time_s"], times, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(s["sdk_frame_id"], arm["sdk_frame_id"])
        for k, field in (("channels","channels"), ("electrode_ids","electrodes"),
                         ("strips","groups"), ("regions","regions")):
            np.testing.assert_array_equal(s[k], surface[field])
        nc = len(s["channels"])
        if (len(set(surface["channels"])) != nc or len(set(surface["electrodes"])) != nc
                or s["valid"].dtype != bool or s["valid"].shape != (n, nc)
                or s["xy_mm"].shape != (nc, 2) or not np.isfinite(s["xy_mm"]).all()):
            raise ValueError("Invalid sleeve map")
        layout = evidence["presets"]["registered"]
        pads = np.array(layout["pads"])
        rows, cols = len(surface["stations"]), surface["columns"]
        if (pads.shape != (nc, 2) or not np.isfinite(pads).all() or (pads < 0).any()
                or (pads >= [rows-1, cols]).any() or len(base64.b64decode(surface["fitRadius"])) != n*rows*cols):
            raise ValueError("Invalid fitted sleeve")
        rms = np.where(s["valid"], s["rms_uv"], np.nan)
        if not (np.isfinite(rms[s["valid"]]).all() and (rms[s["valid"]] >= 0).all()):
            raise ValueError("Invalid signal")
        archived = np.frombuffer(base64.b64decode(evidence["layout"]["rmsUv"]), "<f4").reshape(n, nc)
        np.testing.assert_allclose(archived, rms, equal_nan=True)
        np.testing.assert_allclose(evidence["layout"]["xy"], s["xy_mm"])
        data = {k:surface[k] for k in ("stations","columns","referenceRadial","sign","fitRadius",
                "resolutionMm","unwrappedTurn","groups","regions","channels","electrodes","rmsScale","sizeMm")}
        scene = (replay / "session-09-full-scene.json.gz").read_bytes()
        original = json.loads(gzip.decompress(scene))
        np.testing.assert_allclose(original["times"], times, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(original["skin"]["sleeve"]["channels"], s["channels"])
        return dict(**data, schema=1, name="Session 9", times=rot["times"], frames=s["sdk_frame_id"].tolist(),
                    sceneHash=hashlib.sha256(scene).hexdigest(),
                    rotations=rot["rotations"], quality=rot["quality"], pads=layout["pads"],
                    xy=s["xy_mm"].tolist(), binding=evidence["layout"]["binding"], rms=enc(rms),
                    tracks=observed_bends(arm["hand_landmarks_m"], arm["hand_estimated"]),
                    atlasHash=hashlib.sha256(atlas_path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("review", "replay", "atlas", "output"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    write(a.output, prepare(a.review, a.replay, a.atlas))
