"""Explicit, integrity-checked Google GNM v4 shape assets. No network on import."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

BASE = "https://huggingface.co/google/gnm-v4/resolve/8d61589a34a9d2edbaf29a36bf280421f3aab632/v4_0/"
CHECKS = {
    "body": "262c7a3ff1a3b28926b3b251324a58c465eace7a8d1950c9da28f41db3556353",
    "openxr_head": "92b12b276fa9612c529ff58ff68847691ba31ec3551f498f8f7e32a5dc544229",
}


def asset(root, variant):
    if variant not in CHECKS:
        raise ValueError("Unknown GNM variant")
    return Path(root) / "GNM" / "v4_0" / f"gnm_{variant}.npz"


def verified(data, variant):
    if hashlib.sha256(data).hexdigest() != CHECKS[variant]:
        raise ValueError(f"GNM {variant} failed SHA-256 verification")
    return data


def load(root, variant):
    data = verified(asset(root, variant).read_bytes(), variant)
    return np.load(BytesIO(data), allow_pickle=False)


def install(root, variant):
    path = asset(root, variant)
    if path.exists():
        verified(path.read_bytes(), variant)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(BASE + path.name, timeout=120) as response:
        data = verified(response.read(90_000_000), variant)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path, help="Pose Studio library directory (POSE_STUDIO_HOME)")
    parser.add_argument("--variant", choices=CHECKS)
    args = parser.parse_args()
    for key in [args.variant] if args.variant else CHECKS:
        print(install(args.library, key))


if __name__ == "__main__":
    main()
