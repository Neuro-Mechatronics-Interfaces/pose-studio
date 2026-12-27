"""Offline optical length fit for the display copy of the right arm."""

from copy import copy

import mujoco as mj
import numpy as np


def estimate_length(body, hand, estimated):
    # Use the same wrist agreement tolerance as the timeline solver. Require
    # both estimates here, and exclude gap fills from the hand tracker.
    elbow, wrist, palm = body[:, 14], body[:, 16], hand[:, 0]
    lengths = np.linalg.norm(elbow - palm, axis=1) * 1000
    valid = (~estimated[:, 0] & np.isfinite(lengths)
             & (np.linalg.norm(wrist - palm, axis=1) < .085))
    observed = lengths[valid]
    if len(observed) < 30:
        raise ValueError("Forearm fit needs 30 observed elbow and wrist pairs")
    center = np.median(observed)
    mad = np.median(np.abs(observed - center))
    kept = observed[np.abs(observed - center) <= max(5., 3 * 1.4826 * mad)]
    if len(kept) < 30 or mad > .12 * center:
        raise ValueError("Unstable forearm length observations")
    return dict(lengthMm=float(np.median(kept)), samples=len(kept),
                madMm=float(mad), observed=len(observed))


def calibrated_arm(source, fit):
    """Lengthen only the forearm along its bind axis. Never use for dynamics."""
    from anatomy_sleeve import forearm_frame

    model = copy(source)
    _, axes, length = forearm_frame(model)
    ratio = fit["lengthMm"] / length
    if not .8 <= ratio <= 1.2:
        raise ValueError("Measured length differs from the arm template by over 20%")
    data = mj.MjData(model)
    mj.mj_forward(model, data)

    def axial(matrix):
        axis = matrix.reshape(3, 3).T @ axes[:, 2]
        return np.eye(3) + (ratio - 1) * np.outer(axis, axis)

    for name in ("ulna_r", "radius_r"):
        index = model.body(name).id
        transform = axial(data.xmat[index])
        # This also moves the wrist origin. Descendants keep their own sizes.
        for ids, points in ((model.body_parentid, model.body_pos),
                            (model.jnt_bodyid, model.jnt_pos),
                            (model.site_bodyid, model.site_pos),
                            (model.geom_bodyid, model.geom_pos)):
            points[ids == index] = points[ids == index] @ transform
        for geom in np.flatnonzero(model.geom_bodyid == index):
            if model.geom_type[geom] != mj.mjtGeom.mjGEOM_MESH:
                continue
            mesh = model.geom_dataid[geom]
            if np.count_nonzero((model.geom_dataid == mesh)
                                & (model.geom_type == mj.mjtGeom.mjGEOM_MESH)) != 1:
                raise ValueError("Cannot rescale a shared forearm mesh")
            first = model.mesh_vertadr[mesh]
            points = model.mesh_vert[first:first + model.mesh_vertnum[mesh]]
            points[:] = points @ axial(data.geom_xmat[geom])
    actual = forearm_frame(model)[2]
    if abs(actual - fit["lengthMm"]) > 1:
        raise ValueError("Calibrated wrist does not match the requested length")
    return model, dict(fit, templateMm=length, fittedMm=actual)
