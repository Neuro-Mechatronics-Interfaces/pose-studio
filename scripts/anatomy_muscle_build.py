"""Build a local right-side display atlas from DBCLS OBJ and a weighted reference.
No participant inputs are read by the geometry builder.
"""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import maximum_filter


def enc(x, kind="<f4"):
    return base64.b64encode(np.asarray(x, dtype=kind).tobytes()).decode("ascii")


def dec(x, cols):
    return np.frombuffer(base64.b64decode(x), "<f4").reshape(-1, cols)


def write(path, data):
    root = Path(__file__).resolve().parents[1]
    if (root/"pyproject.toml").exists() and path.resolve().is_relative_to(root):
        raise ValueError("Keep generated data outside the application checkout")
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(payload, compresslevel=5, mtime=0))
    print(path, path.stat().st_size)


def obj(archive, key):
    lines = archive.read(f"BodyParts3D_3.0_obj_99/{key}.obj").splitlines()
    points = np.array([l.split()[1:4] for l in lines if l.startswith(b"v ")], float)
    triangles = np.array([[int(s.split(b"/")[0])-1 for s in l.split()[1:]]
                          for l in lines if l.startswith(b"f ")])
    if (triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.min() < 0
            or triangles.max() >= len(points) or not np.isfinite(points).all()):
        raise ValueError(f"Invalid surface {key}")
    points, remap = np.unique(points, axis=0, return_inverse=True)
    return points[:, [0, 2, 1]] * [1, 1, -1], remap.ravel()[triangles]


def occlusion(parts):
    """Approximate bind-pose ambient visibility by orthographic depth comparisons."""
    chunks, normals = [], []
    for _, _, points, faces in parts:
        a,b,c = points[faces].transpose(1,0,2)
        area = np.cross(b-a,c-a)
        n = np.zeros_like(points)
        for k in range(3):
            np.add.at(n,faces[:,k],area)
        normals.append(n / np.maximum(1e-9,np.linalg.norm(n,axis=1,keepdims=True)))
        chunks.append(points)
    n = np.vstack(normals)
    pts = np.vstack(chunks)
    dark, count = np.zeros(len(n)), np.zeros(len(n))
    for i in range(64):
        z = (2*i+1)/64-1
        t = 2.39996323*i
        view = np.array([np.cos(t)*np.sqrt(1-z*z),np.sin(t)*np.sqrt(1-z*z),z])
        across = np.array([-np.sin(t),np.cos(t),0])
        coords = pts @ np.column_stack([across,np.cross(view,across),view])
        xy = np.rint((coords[:,:2]-coords[:,:2].min(0))*2).astype(int)
        surface = np.full(xy.max(0)+1, -1e5)
        np.maximum.at(surface,tuple(xy.T),coords[:,2])
        dz = maximum_filter(surface,size=3)[tuple(xy.T)]-coords[:,2]
        weight = np.maximum(0,n @ view)
        dark += weight*np.clip((dz-1.0)/2,0,1)
        count += weight
    ambient = np.clip(1-.79*dark/np.maximum(count,1),.21,1)
    return np.split(ambient,np.cumsum([len(p) for p in chunks])[:-1])


def build_atlas(archive, reference, lookup):
    ref = json.loads(reference.read_bytes())
    catalog = json.loads(lookup.read_bytes())
    joints = ref["joints"]
    layers = {m["id"]: m for m in ref["layers"]}
    labels = {m["rig_id"]: m for m in catalog["layers"]}
    parts = []
    with ZipFile(archive) as z:
        for layer in ref["layers"]:
            name = layer["id"]
            label = labels.get(name, {})
            if name == "flexor_retinaculum_r":
                items = [{"id":"FMA40120", "name":"flexor retinaculum of right wrist"}]
            elif name in labels:
                items = label["bodyparts3d_3_0"]
            else:
                items = [b for b in catalog["bones_3_0"] if b["id"] in layer["fma"]]
            for item in items:
                x, tri = obj(z, item["id"])
                parts.append((name, item, x, tri))
    # The releases share a neutral posture. Estimate a single global translation
    # from extrema of corresponding structures, keeping bone lengths unchanged.
    shifts = []
    for name, layer in layers.items():
        src = np.vstack([x for g, _, x, _ in parts if g == name])
        dst = dec(layer["rest"], 3)
        shifts.append((dst.min(0)+dst.max(0)-src.min(0)-src.max(0))/2)
    shift = np.median(shifts, axis=0)
    if np.max(np.linalg.norm(shifts-shift, axis=1)) > 20:
        raise ValueError("Unexpected neutral atlas alignment")
    print("Translation (mm)", shift, "median center residual", np.median(np.linalg.norm(shifts-shift,axis=1)))
    out = []
    for (name, item, x, tri), visibility in zip(parts, occlusion(parts)):
        layer = layers[name]
        x += shift
        trees = cKDTree(dec(layer["rest"], 3))
        dist, nearest = trees.query(x, k=6)
        w = 1/(dist**2+1.0)
        w /= w.sum(1, keepdims=True)
        raw = layer["raw"]
        inf = np.zeros((len(x), len(joints)))
        for source, weights in zip(dec(raw["bone"], 4).T, dec(raw["weight"], 4).T):
            np.add.at(inf, (np.arange(len(x))[:, None], source[nearest].astype(int)), weights[nearest]*w)
        if layer["layer"] == "bones":
            # Each bone is rigid. Use explicit segment IDs for the phalanges.
            joint = int(inf.sum(0).argmax())
            if name == "hand_bones_r":
                b = int(item["id"][3:])
                seg = "hand_r"
                if b in (24450, 24459, 24464):
                    seg = {24450:"thumb_02_r", 24459:"thumb_03_r", 24464:"thumb_01_r"}[b]
                elif 24451 <= b <= 24463:
                    digit = ["index", "middle", "ring", "little"][(b-(24451 if b < 24460 else 24460))%4]
                    seg = f"{digit}_0{1 if b < 24455 else 2 if b < 24460 else 3}_r"
                joint = [j["name"] for j in joints].index(seg)
            inf.fill(0)
            inf[:, joint] = 1
        ids = np.argsort(-inf, axis=1)[:, :4]
        weights = np.take_along_axis(inf, ids, axis=1)
        weights /= weights.sum(1, keepdims=True)
        if not np.isfinite(weights).all():
            raise ValueError("Unbound surface")
        out.append(dict(id=item["id"], label=item["name"], group=name, layer=layer["layer"],
                        points=enc(x), faces=enc(tri,"<u4"), bones=enc(ids,"u1"), weights=enc(weights),
                        visibility=enc(np.round(visibility*255),"u1")))
    print(len(out), "objects", sum(len(x) for _,_,x,_ in parts), "vertices", sum(len(f) for _,_,_,f in parts), "triangles")
    return dict(schema=1, joints=joints, parts=out, credit=ref["credit"], shift=shift.tolist(),
                labels={k:v["rig_label"] for k,v in labels.items()},
                routes={k:v["myohand_r_label_candidates"] for k,v in labels.items()},
                referenceHash=hashlib.sha256(reference.read_bytes()).hexdigest(),
                changes="Right 3.0 subset, welded vertices, axes and origin changed, approximate transferred skin weights.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("archive", "reference", "lookup", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    write(args.output, build_atlas(args.archive, args.reference, args.lookup))
