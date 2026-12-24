"""GNM OpenXR expression preview from recorded, head-local FaceEMG landmarks."""
import numpy as np

from .face_grids import drape_grid, grid_pitch_error, rigid_fit
from .gnm import load

CONTROLS = ("jaw_drop", "eyes_closed_l", "eyes_closed_r", "lip_corner_puller_l",
            "lip_corner_puller_r", "inner_brow_raiser_l", "inner_brow_raiser_r",
            "lip_pucker_l", "lip_pucker_r")


def face_frame(points):
    """Use the eye line and forehead axis, with coordinates in outer-eye spans."""
    points = np.asarray(points, dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("Invalid landmarks")
    x = points[263]-points[33]
    span = np.linalg.norm(x)
    if span < 1e-6:
        raise ValueError("No eye span")
    x = x/span
    y = points[10]-points[152]
    y -= x*(x@y)
    if np.linalg.norm(y) < 1e-6:
        raise ValueError("No forehead axis")
    y /= np.linalg.norm(y)
    frame = np.stack([x,y,np.cross(x,y)], axis=1)
    return (points-points[[33,263]].mean(0)) @ frame/span, frame


def coefficients(frames, valid):
    """Conservative relative motion proxies. No neural fitting or participant identity."""
    def aperture(a,b):
        return np.abs(frames[:,a,1]-frames[:,b,1])

    def ref(v, q=50):
        return np.percentile(v[valid], q)

    jaw = aperture(13,14)
    values = [(jaw-ref(jaw,10))/.245]
    for a,b in [(386,374),(159,145)]:
        eye = aperture(a,b)
        values.append(1-eye/max(.025,ref(eye,85)))
    for index in (291,61):
        x = abs(frames[:,index,0])
        y = frames[:,index,1]-frames[:,[13,14],1].mean(1)
        values.append((x-ref(x,15)+y-ref(y,15))/.15)
    for index in (336,107):
        y = frames[:,index,1]
        values.append((y-ref(y,30))/.09)
    width = frames[:,291,0]-frames[:,61,0]
    values.extend([(ref(width)-width)/.17]*2)
    result = np.clip(np.column_stack(values),0,1)
    result[~valid] = 0
    return result


def pitch_corrections(rest, changes, motion, spec):
    """Relax stretched neighbors locally before resorting to a rigid grid.

    Start before the hard limit so crossing it doesn't snap every contact to a
    rigid pose. Each frame is independent, including when scrubbing backwards.
    """
    limit = .15 * min(spec.row_pitch_mm, spec.column_pitch_mm)
    slack = .10 * min(spec.row_pitch_mm, spec.column_pitch_mm)
    ids = np.arange(len(rest)).reshape(spec.rows, spec.columns)
    start = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
    end = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
    pitch = np.r_[np.full(ids[:-1].size, spec.row_pitch_mm),
                  np.full(ids[:, :-1].size, spec.column_pitch_mm)]
    for i, weights in enumerate(motion):
        posed = rest + np.einsum("i,ijk->jk", weights, changes)
        if grid_pitch_error(posed, spec) <= slack:
            continue
        # A grid-wide change of scale cannot be corrected by moving just a
        # few neighbors. Keep the calibrated template in this case.
        lengths = np.linalg.norm(posed[end] - posed[start], axis=1)
        if np.all(np.abs(lengths - pitch) > limit):
            fixed = rigid_fit(rest, posed)
            yield i, fixed, float(np.linalg.norm(fixed - posed, axis=1).max())
            continue
        fixed = posed.copy()
        for _ in range(16):
            edge = fixed[end] - fixed[start]
            length = np.linalg.norm(edge, axis=1)
            excess = length - np.clip(length, pitch - slack, pitch + slack)
            # Each contact has at most four neighbors. Split each correction
            # equally at both ends, damping concurrent corrections at corners.
            shift = edge * (.25 * excess / np.maximum(length, 1e-8))[:, None]
            np.add.at(fixed, start, shift)
            np.add.at(fixed, end, -shift)
        if grid_pitch_error(fixed, spec) > limit:
            fixed = rigid_fit(rest, posed)
        yield i, fixed, float(np.linalg.norm(fixed - posed, axis=1).max())


def grid_corners(board, spec, reference):
    """Omit unresolved layouts instead of guessing a cheek or grid orientation."""
    if (board["kind"] != "grid" or board.get("columns") != spec.columns
            or len(board["contacts"]) != spec.rows * spec.columns):
        return None
    try:
        indices = np.asarray([item["indices"] for item in board["anchors"]])
        weights = np.asarray([item["weights"] for item in board["anchors"]], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if (indices.shape != (4, 3) or weights.shape != indices.shape
            or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= len(reference))
            or not np.isfinite(weights).all() or np.any(weights < -1e-5)
            or not np.allclose(weights.sum(1), 1, atol=1e-4)):
        return None
    return np.einsum("ij,ijk->ik", weights, reference[indices])


def grids(replay, vertices, faces, exterior, eye, deltas, motion, pack):
    """Project supplied grid corners onto a cheek tangent chart, using the supplied pitch."""
    if not replay.preview_spec:
        return []
    spec = replay.preview_spec
    ref, _ = face_frame(replay.reference)
    result = []
    for board in replay.boards:
        corners = grid_corners(board, spec, ref)
        if corners is None:
            continue
        # The template has no measured participant scale. Use a nominal 92 mm
        # outer eye span for this illustrative transfer only.
        corners *= 92
        sign = np.sign(corners[:,0].mean())
        angle = sign*np.deg2rad(32)
        c,s = np.cos(angle),np.sin(angle)
        axes = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        chart = (vertices-eye) @ axes
        marks = (corners @ axes)[:,:2]
        visible = exterior[faces].all(1) & ((vertices[faces,2].mean(1) > eye[2]-50))
        visible &= (abs(chart[faces,:2].mean(1)-marks.mean(0)) < 36).all(1)
        if not visible.any():
            continue
        try:
            binding, err = drape_grid(chart,faces[visible],spec,marks)
        except ValueError:
            continue
        if err <= .15*min(spec.row_pitch_mm,spec.column_pitch_mm):
            rest = binding.move(vertices)
            changes = np.stack([binding.move(delta) for delta in deltas])
            corrections = {i: dict(points=pack(xyz), gap=gap) for i, xyz, gap
                           in pitch_corrections(rest, changes, motion, spec)}
            result.append(dict(label=board["label"], indices=binding.indices.tolist(),
                               weights=binding.weights.tolist(), pitchErrorMm=err,
                               corrections=corrections))
    return result


def head(root, pack, bundle=None):
    with load(root, "openxr_head") as z:
        v = z["template_vertex_positions"]*1000
        joints = dict(zip(z["joint_names"], z["template_joint_positions"]))
        eye = (joints["left_eye"] + joints["right_eye"]) * 500
        triangles = z["triangles"]
        groups = dict(zip(z["vertex_group_names"],z["vertex_groups"]))
        # This opaque pass would otherwise cover the irises with the corneal shell.
        triangles = triangles[~(groups["eye_exteriors"][triangles] > .5).all(1)]
        names = list(z["expression_names"])
        deltas = z["expression_basis"][[names.index(k) for k in CONTROLS]]*1000
    colors = np.tile([.77,.53,.40], (len(v),1))
    for name,color in (("mouth_sock",[.25,.06,.07]),("tongue",[.65,.22,.24]),
                       ("gums",[.52,.18,.19]),("teeth",[.94,.91,.83]),
                       ("scleras",[.91,.88,.82]),("irises",[.20,.33,.31]),
                       ("pupils",[.03,.04,.055]),("lower_lip",[.66,.33,.29]),
                       ("upper_lip",[.57,.26,.23])):
        mask = groups[name][:,None]
        colors += (color-colors)*mask
    result = dict(points=pack(v), faces=pack(triangles), colors=pack(colors),
                  deltas=pack(deltas), controls=CONTROLS, grids=[])
    if bundle is None:
        return result
    from .face_replay import FaceReplay
    f = FaceReplay(bundle)
    local = np.zeros_like(f.points)
    turns = np.tile(np.eye(3),(len(f.times),1,1))
    valid = f.flags != 0
    for i in np.flatnonzero(valid):
        try:
            local[i], turns[i] = face_frame(f.points[i])
        except ValueError:
            valid[i] = False
    if not valid.any():
        raise ValueError("No usable tracked face frames")
    motion = coefficients(local, valid)
    note = (f.preview or {}).get("reason") or "Landmarks only · EMG not displayed"
    result.update(times=f.times.tolist(), flags=np.where(valid,f.flags,0).tolist(),
                  frames=pack(motion), rotations=pack(turns.transpose(0,2,1)),
                  grids=grids(f,v,triangles,groups["skin_exterior"]>.5,eye,deltas,motion,pack),
                  note=note)
    return result
