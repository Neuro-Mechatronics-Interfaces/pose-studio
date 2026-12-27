"""Fetch and verify the optional CC0 MakeHuman graphical assets outside Git."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from anatomy_library import library_path


PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((PROJECT / "models/manifests/makehuman.json").read_text())
REVISION = MANIFEST["commit"]
FOLDER = f"makehuman-{REVISION[:8]}"
LEGACY = PROJECT.parent / "External_Resources" / FOLDER
ROOT = library_path().parent / FOLDER


def resources(download=False):
    # A wheel's share directory is not the source checkout and can be read-only.
    root = LEGACY if LEGACY.is_dir() and not ROOT.exists() and not download else ROOT
    if download:
        root.mkdir(exist_ok=True, parents=True)
    for relative, digest in MANIFEST["sha256"].items():
        path = root / Path(relative).name
        missing = not path.is_file()
        if missing and download:
            url = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{REVISION}/{relative}"
            with urlopen(url, timeout=30) as response:
                data = response.read(4_000_000)
        elif missing:
            return None
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"MakeHuman asset failed SHA-256 verification: {path}")
        if missing:
            path.write_bytes(data)
    return root


if __name__ == "__main__":
    print(resources(download=True))
