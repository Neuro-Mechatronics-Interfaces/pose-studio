"""Optional, local-only anatomical reference and explicitly selected replay."""
from hashlib import sha256
from pathlib import Path
import gzip
import json

from anatomy_library import library_path


def pages(ui, replay=None, full=None):
    folder = library_path().parent / "MuscleViz"
    atlas = folder / "atlas.json.gz"
    vendor = folder / "three.min.js"
    if not (atlas.is_file() and vendor.is_file()):
        if replay is not None:
            raise ValueError(f"Install the Muscle Viz reference and Three.js in {folder}")
        return {}, False
    lib = vendor.read_bytes()
    if sha256(lib).hexdigest() != "7ae04663bb431808bc025280122162029ea3a354efc5fcca8bd8f95d1a1933e9":
        if replay is not None:
            raise ValueError("Expected the vetted Three.js r128 build")
        return {}, False
    payload = atlas.read_bytes()
    mapping = {"/muscle": ("text/html; charset=utf-8", (ui/"muscle.html").read_bytes(), None),
               "/muscle/three.js": ("text/javascript", lib, None),
               "/muscle/atlas": ("application/json", payload, "gzip")}
    for filename in ("muscle.css", "muscle.js", "muscle_scene.js", "muscle_heat.js", "muscle_routes.js",
                     "muscle_live.js"):
        mime = "text/css" if filename.endswith(".css") else "text/javascript"
        mapping["/muscle/"+filename] = (mime, (ui/filename).read_bytes(), None)
    if replay is not None:
        blob = Path(replay).read_bytes()
        info = json.loads(gzip.decompress(blob))
        if info.get("schema") != 1 or info.get("atlasHash") != sha256(payload).hexdigest():
            raise ValueError("Muscle replay and reference differ. Rebuild the paired replay.")
        mapping["/muscle/replay"] = ("application/json", blob, "gzip")
    mapping["/muscle/config"] = ("application/json", json.dumps(dict(replay=replay is not None)).encode(), None)
    linked = bool(replay and full and info.get("sceneHash") == sha256(full).hexdigest())
    return mapping, linked
