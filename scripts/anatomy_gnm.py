"""Retarget Google GNM v4 surfaces to existing Studio tracks without changing motion."""
from base64 import b64decode

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from pose_studio.gnm import load
from anatomy_blend import elbow_weights


def roles():
    from anatomy_rig import DIGITS, PHALANGES

    result = dict(hips="hips", spine="spine_1", chest="spine_2", upperChest="spine_3",
                  neck="neck", head="head")
    for side in ("left", "right"):
        for label, name in zip(("UpperLeg", "LowerLeg", "Foot", "Toes", "Shoulder",
                                "UpperArm", "LowerArm", "Hand"),
                               ("leg", "knee", "foot", "toe_base", "shoulder", "arm", "elbow", "hand")):
            result[side + label] = side + "_" + name
        for digit in DIGITS:
            slug = "pinky" if digit == "Little" else digit.lower()
            labels = ("Metacarpal", "Proximal", "Distal") if digit == "Thumb" else PHALANGES
            for i, label in enumerate(labels, 1):
                result[side + digit + label] = f"{side}_hand_{slug}_{i}"
    return result


def unpack(text):
    return np.frombuffer(b64decode(text, validate=True), "<f4")


def project(points, vertices, faces):
    """Closest surface attachment among nearby triangles, including their edges."""
    triangles = vertices[faces]
    near = cKDTree(triangles.mean(1)).query(points, k=min(24, len(faces)))[1].reshape(len(points), -1)
    a, b, c = triangles[near].transpose(2, 0, 1, 3)
    dot = lambda u, v: np.einsum("...i,...i->...", u, v)
    d, e, p = b-a, c-a, points[:, None]-a
    dd, ee, de = dot(d,d), dot(e,e), dot(d,e)
    det = dd*ee-de*de
    v = (ee*dot(d,p)-de*dot(e,p)) / np.maximum(det, 1e-20)
    w = (dd*dot(e,p)-de*dot(d,p)) / np.maximum(det, 1e-20)
    weights = np.stack((1-v-w, v, w), -1)
    error = np.where((weights.min(-1) >= 0) & (det > 1e-20),
                     np.linalg.norm(p-v[...,None]*d-w[...,None]*e, axis=-1), np.inf)
    for i, (start, end) in enumerate(((a,b), (b,c), (c,a))):
        edge = end-start
        offset = points[:, None]-start
        t = np.clip(dot(offset,edge)/np.maximum(dot(edge,edge), 1e-20), 0, 1)
        dist = np.linalg.norm(offset-t[...,None]*edge, axis=-1)
        better = dist < error
        weights[better] = 0
        weights[...,i][better] = 1-t[better]
        weights[...,(i+1)%3][better] = t[better]
        error = np.minimum(dist, error)
    index = np.arange(len(points)), error.argmin(1)
    return faces[near[index]], weights[index], error[index]


def fit_sleeve_radius(vertices, original, wrist, elbow):
    """Match the reference forearm radius, preserving axial and angular position."""
    axis = elbow-wrist
    length = np.linalg.norm(axis)
    if length < .01:
        raise ValueError("Degenerate forearm axis")
    axis /= length

    def cylindrical(points):
        delta = points-wrist
        height = delta @ axis
        radial = delta-height[:,None]*axis
        radius = np.linalg.norm(radial,axis=1)
        direction = radial / np.maximum(radius[:,None],1.e-8)
        return np.column_stack((height,direction*.04)), radius

    old = unpack(original["restPoints"]).reshape(-1,3)/1000
    bones = unpack(original["bone"]).reshape(len(old), 4)
    weights = unpack(original["weight"]).reshape(len(old), 4)
    tracks = original["tracks"]
    if (not np.isfinite(bones).all() or (bones % 1).any() or (bones < 0).any()
            or (bones >= len(tracks)).any() or not np.isfinite(weights).all()):
        raise ValueError("Invalid sleeve skin influences")
    # Older scenes retain hidden torso geometry beside the arm. In cylindrical
    # coordinates those vertices can be closer than the actual forearm skin.
    forearm = np.isin(tracks, ["skin/ulna_r", "skin/radius_r"])[bones.astype(int)]
    src, radii = cylindrical(old)
    use = ((weights * forearm).sum(1) >= .5) & (src[:,0] > .005) & (src[:,0] < length+.01) & (radii < .092)
    if use.sum() < 8:
        raise ValueError("Insufficient reference forearm vertices")
    query, current = cylindrical(vertices)
    distance, index = cKDTree(src[use]).query(query, k=min(32, use.sum()))
    w = np.exp(-.5 * (distance / .015)**2)
    wanted = np.divide((w*radii[use][index]).sum(1), w.sum(1), out=current.copy(), where=w.sum(1)>1e-8)
    t = np.clip(np.minimum(query[:,0]/.050, (length-query[:,0])/.070), 0, 1)
    change = np.clip(wanted-current, -.018, .018)*t*t*(3-2*t)
    return vertices + query[:,1:]*(change/.04)[:,None]


def relax_registration(source, fitted, faces, transforms):
    """Reconcile offsets where neighboring vertices use different segment scales.

    A screened Poisson solve preserves local shape at the knuckles. Each face
    predicts its three edge vectors using the mean of its joint transforms.
    Only connected vertices share these constraints, never adjacent fingers.
    """
    a, b, c = np.vstack((faces, faces[:, [1, 2, 0]], faces[:, [2, 0, 1]])).T
    ac, bc = source[a] - source[c], source[b] - source[c]
    area2 = np.linalg.norm(np.cross(ac, bc), axis=1)
    cot = .5 * np.einsum("ij,ij->i", ac, bc) / np.maximum(area2, 1e-12)
    gradients = np.tile(transforms[faces].mean(1), (3, 1, 1))
    delta = np.einsum("ijk,ik->ij", gradients, source[a] - source[b])
    offsets = np.zeros_like(fitted)
    np.add.at(offsets, a, cot[:, None] * delta)
    np.add.at(offsets, b, -cot[:, None] * delta)
    graph = csr_matrix((np.r_[cot, cot], (np.r_[a, b], np.r_[b, a])), shape=(len(fitted),)*2)
    # Reduce anchoring in dense mesh patches (<20 mm² per vertex) where
    # independent bone offsets can exceed the size of the triangles.
    area = np.bincount(a, weights=area2, minlength=len(fitted)) / 6
    anchor = np.where(area < 20e-6, .004, .05)
    laplacian = diags(np.asarray(graph.sum(1)).ravel() + anchor) - graph
    points = spsolve(laplacian.tocsc(), offsets + anchor[:, None] * fitted)
    if not np.isfinite(points).all():
        raise ValueError("Invalid GNM surface registration")
    return points


def register_trunk_and_feet(model, rest, points, weights, tracks):
    """Match visible MyoSim meshes, not joint origins (notably neck and heel)."""
    from anatomy_registration import bounds, ramp
    from anatomy_skin import bone_cloud

    def landmarks(track, *parts):
        surface = points[weights[:, tracks.index(track)] > .5]
        meshes = [model.geom(i).name for i in np.flatnonzero(model.geom_group == 0)
                  if model.body(model.geom_bodyid[i]).name in parts]
        bones = bone_cloud(model, rest, meshes)
        if not len(surface) or bones is None:
            raise ValueError(f"Missing GNM registration landmarks for {track}")
        return *bounds(surface), *bounds(bones)

    scalp, size, skull, span = landmarks("head", "head")
    chest, extent, ribs, cage = landmarks("torso", "torso")
    pelvis, _, hip, _ = landmarks("sacrum", "sacrum", "pelvis")
    # Absolute dimensions are in metres. Keep the head rigidly aligned above
    # the jaw and distribute the depth mismatch over the upper back and neck.
    x = abs(points[:, 0] - hip[0])
    z = points[:, 2]
    crown = skull + (points - scalp) * ((span + [.035, .043, .020]) / size)
    trunk = points.copy()
    trunk[:, 1] = ribs[1] + (points[:, 1] - chest[1]) * (cage[1] + .070) / extent[1]
    trunk[:, 0] = ribs[0] + (points[:, 0] - chest[0]) * .94
    waist = ramp(z, pelvis[2] - .06, chest[2] - .08)
    base = points + ramp(z, pelvis[2] - .18, pelvis[2])[:, None] * [0, hip[1] - pelvis[1], 0]
    trunk = base + waist[:, None] * (trunk - base)
    neck = ramp(z, chest[2] + .035, scalp[2] - size[2]/2)
    trunk += neck[:, None] * (crown - trunk)
    shoulder = rest.body("humerus_r").xpos[2]
    reach = ramp(z, shoulder - .30, shoulder)
    midline = 1 - ramp(x, .175 - .069*reach, .275 - .035*reach)
    result = points + midline[:, None] * (trunk - points)
    for side in ("_r", "_l"):
        foot, shin = "calcn" + side, "tibia" + side
        origin, size, center, span = landmarks(foot, foot, "talus" + side, "toes" + side)
        target = center + (points - origin) * ((span + [.024, .038, .029]) / size)
        target[:, 2] += .0005
        lower = weights[:, tracks.index(foot)] + weights[:, tracks.index(shin)]
        fade = 1 - ramp(z, origin[2] + size[2]/2, origin[2] + size[2]/2 + .14)
        result += (lower * fade)[:, None] * (target - points)
    return result


def blend_knuckles(weights, tracks, faces):
    """Reduce abrupt changes of influence on the webbing between digits.

    Diffuse only over mesh edges, separately from the fitted vertex positions.
    Keep the fingertip anchors and all non-finger vertices fixed.
    """
    fingers = [k for k, name in enumerate(tracks)
               if name.startswith(("firstmc_", "proximal_thumb_", "distal_thumb_"))
               or name[0].isdigit() or name.startswith(("midph", "distph"))]
    distal = [k for k in fingers if tracks[k].startswith(("distph", "distal_thumb_"))]
    if not fingers:
        return
    active = (weights[:, fingers].sum(1) > .001) & (weights[:, distal].sum(1) < .99)
    if not active.any():
        return
    graph = csr_matrix((np.ones(faces.size), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
                       shape=(len(weights),)*2)
    graph = (graph + graph.T)[active]
    graph.data.fill(1.)
    degree = np.asarray(graph.sum(1))
    if (degree == 0).any():
        raise ValueError("Disconnected GNM finger vertex")
    for _ in range(16):
        weights[active] = .5 * (weights[active] + (graph @ weights) / degree)


def arm_cut(vertices, faces, weights, shoulder, elbow):
    """Trim the open shoulder of an arm-only replay with a plane normal to the humerus."""
    axis = elbow - shoulder
    length = np.linalg.norm(axis)
    if length < .1:
        raise ValueError("Degenerate upper arm")
    height = (vertices - shoulder) @ (axis / length) - .085
    inside = height[faces] >= 0
    points = np.column_stack((vertices, weights))
    crossings, extra, border = {}, [], []
    for face in faces[inside.any(1) & ~inside.all(1)]:
        polygon = []
        for i, end in enumerate(face):
            start = face[i-1]
            if (height[start] < 0) != (height[end] < 0):
                edge = tuple(sorted((start, end)))
                if edge not in crossings:
                    t = height[start] / (height[start] - height[end])
                    crossings[edge] = len(points) + len(extra)
                    extra.append(points[start] + t * (points[end] - points[start]))
                polygon.append(crossings[edge])
            if height[end] >= 0:
                polygon.append(end)
        for i in range(1, len(polygon)-1):
            border.append([polygon[0], polygon[i], polygon[i+1]])
    if not border:
        return vertices, faces, weights
    kept = np.vstack((faces[inside.all(1)], border))
    used, inverse = np.unique(kept, return_inverse=True)
    result = np.vstack((points, extra))[used]
    return result[:, :3], inverse.reshape(-1, 3), result[:, 3:]


def rebind(sleeve, original, vertices, faces, pack):
    old = unpack(original["restPoints"]).reshape(-1,3)
    indices = unpack(sleeve["indices"]).reshape(-1,3)
    weights = unpack(sleeve["weights"]).reshape(-1,3)
    if (not len(indices) or indices.shape != weights.shape or not np.isfinite(indices).all()
            or (indices < 0).any() or (indices >= len(old)).any() or (indices % 1).any()
            or not np.isfinite(weights).all() or (weights < -1e-5).any() or (weights > 1.00001).any()
            or not np.allclose(weights.sum(1), 1, rtol=0, atol=1e-4)):
        raise ValueError("Invalid source sleeve binding")
    ids = indices.astype(int)
    targets = np.einsum("ij,ijk->ik", weights, old[ids])
    unique, index = np.unique(targets, axis=0, return_inverse=True)
    nodes, w, distance = project(unique, vertices, faces)
    if not np.isfinite(distance).all() or distance.max() > 25:
        raise ValueError("GNM forearm too far from the original sleeve binding")
    return dict(sleeve, indices=pack(nodes[index]), weights=pack(w[index]),
                gnmShiftMm=np.percentile(distance, [50,95,100]).tolist())


def body(root, model, pack, original=None):
    """Use the 64 control weights and Studio's own radius and joint transforms."""
    from anatomy_rig import register_skeleton
    from male_surface import bind_pose

    rest = bind_pose(model)
    with load(root, "body") as z:
        names = list(z["joint_names"])
        positions = dict(zip(names, z["template_joint_positions"].astype(float)))
        roles_by_name = roles()
        source = {k:positions[v] for k,v in roles_by_name.items()}
        v = z["template_vertex_positions"].astype(float)
        faces = z["triangles"]
        groups = dict(zip(z["vertex_group_names"], z["vertex_groups"]))
        skin = z["skinning_weights"]
        parents = z["joint_parent_indices"]
    frames = {}
    if original is not None:
        inv = unpack(original["inverseFrames"]).reshape(-1,4,4).transpose(0,2,1)
        frames = dict(zip((k.removeprefix("skin/") for k in original["tracks"]), inv, strict=True))
    def target(name):
        if name in frames:
            return np.linalg.inv(frames[name])[:3,3].astype(float)/1000
        return rest.body(name).xpos

    mapping, rot, offset = register_skeleton(roles_by_name, source, target)
    for i, name in enumerate(names):
        if name not in mapping:
            mapping[name] = mapping[names[parents[i]]]
    tracks = sorted({row[0] for row in mapping.values()})
    if frames:
        tracks = [k for k in tracks if k in frames and k.endswith("_r") and k != "clavicle_r"]
        if not {"humerus_r","ulna_r","lunate_r"} <= set(tracks):
            raise ValueError("Missing right-arm binding")
    xyz = v @ rot.T + offset
    fitted = np.zeros_like(xyz)
    transforms = np.zeros((len(xyz), 3, 3))
    weights = np.zeros((len(xyz), len(tracks)))
    for name, share in zip(names, skin):
        bone, transform, shift, _ = mapping[name]
        if bone not in tracks:
            continue
        mask = share > 0
        weights[:,tracks.index(bone)] += share
        fitted[mask] += (xyz[mask] @ transform.T + shift) * share[mask,None]
        transforms[mask] += transform * share[mask,None,None]
    total = weights.sum(1)
    faces = faces[(total[faces] > .61).all(1)]
    used, inverse = np.unique(faces, return_inverse=True)
    faces = inverse.reshape(-1,3)
    fitted = fitted[used] / total[used,None]
    fitted = relax_registration(xyz[used], fitted, faces, transforms[used] / total[used,None,None])
    xyz = v[used]
    weights = weights[used] / total[used,None]
    if frames:
        fitted, faces, weights = arm_cut(fitted, faces, weights, target("humerus_r"), target("ulna_r"))
        fitted = fit_sleeve_radius(fitted,original,target("lunate_r"),target("ulna_r"))
    else:
        fitted = register_trunk_and_feet(model, rest, fitted, weights, tracks)
    for side in ("_r","_l"):
        if "ulna"+side not in tracks or (frames and "radius"+side not in frames):
            continue
        elbow_weights(fitted, weights, tracks, side, target)
        elbow = target("ulna"+side)
        axis = target("lunate"+side)-elbow
        u = np.clip((fitted-elbow) @ axis / (axis@axis), 0, 1)
        column = tracks.index("ulna"+side)
        spin = weights[:,column]*(.10+.82*u)
        weights[:,column] -= spin
        weights = np.column_stack((weights,spin))
        tracks.append("radius"+side)
    blend_knuckles(weights, tracks, faces)
    bone = np.argsort(-weights, axis=1)[:,:4]
    weight = np.take_along_axis(weights, bone, axis=1)
    weight /= weight.sum(1,keepdims=True)
    inverse = np.repeat(np.eye(4)[None],len(tracks),axis=0)
    for i,k in enumerate(tracks):
        if frames:
            inverse[i] = frames[k]
        else:
            inverse[i,:3,:3] = rest.body(k).xmat.reshape(3,3).T
            inverse[i,:3,3] = -inverse[i,:3,:3] @ target(k)*1000
    result = dict(profile="gnm-v4", tracks=["skin/"+k for k in tracks], faces=pack(faces),
                  restPoints=pack(fitted*1000), weight=pack(weight), bone=pack(bone),
                  inverseFrames=pack(inverse.transpose(0,2,1)))
    if frames:
        result["sleeve"] = rebind(original["sleeve"], original, fitted*1000, faces, pack)
        return result

    # Bind garment and eye colours to the original surface so they follow articulation.
    x, y, _ = xyz.T
    arm = (abs(x) > .20) & (y>.72)
    region = np.where(y>1.48,0,np.where(arm,2,np.where(y<1.00,3,1)))
    coords = xyz * 1000
    for eye in ("left_eye", "right_eye"):
        mask = groups[eye][used] > .5
        coords[mask] -= positions[eye] * 1000
        coords[mask, 1] += 10000  # Eye-local coordinates for the opaque cornea.
    result.update(regions=pack(region), material=pack(coords))
    return result
