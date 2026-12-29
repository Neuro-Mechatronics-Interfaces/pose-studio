"""Joint-space contact projection for offline right-hand replay."""

import mujoco as mj
import numpy as np
from scipy.spatial.distance import cdist


# Sample three phalanges, leaving the common knuckle web free. Dimensions
# in mm are soft-pad clearance targets, not measured participant radii.
_STATIONS = np.array([.45, .63, .82, 1., 1.33, 1.67, 2., 2.4, 2.8, 3.])
_BLEND = np.maximum(0., 1. - np.abs(_STATIONS[:, None] - np.arange(4)))
_RADIUS = np.array([6., 6.4, 6.5, 6.5, 6.4, 6.2, 6., 5.8, 5.4, 4.])
_LEFT, _RIGHT = np.triu_indices(5, 1)
_N = len(_STATIONS)


class FingerContact:
    """Solve all digit pairs together while preserving the optical flexion fit.

    Use a private FK state in the palm frame. Never feed the correction
    back into optical IK or modify the wrist, arm or distal joint angles.
    """

    def __init__(self, pose=None, *, hand=None):
        """Bind either a single-hand PoseModel or a bilateral rig's Hand."""
        self.model = pose.model if hand is None else hand.model
        self.state = mj.MjData(self.model)
        if hand is None:
            self.state.qpos[:] = pose.base
            self.ids = np.array(pose.groups)
            self.origin = pose.digit_origin * 1000
            self.basis = pose.digit_basis
            self.tips = pose.tips
        else:
            from .live_pose_models import palm_frame

            self.ids = hand.digits.copy()
            self.tips = hand.tips
            mj.mj_kinematics(self.model, self.state)
            points = np.empty((21, 3))
            points[0] = self.state.xanchor[hand.wrist[-1]]
            points[1:].reshape(5, 4, 3)[:, :3] = self.state.xanchor[hand.anchors]
            points[4::4] = self.state.site_xpos[self.tips]
            self.origin, self.basis = palm_frame(points * 1000)
            # The cross product used by palm_frame reverses under reflection.
            if self.model.joint(int(self.ids[1, 0])).name.endswith("_l"):
                self.basis[:, 2] *= -1
        self.groups = self.model.jnt_qposadr[self.ids]
        self.joints = self.groups[:, :2]
        self.anchors = self.ids[:, [0, 2, 3]]
        self.lo, self.hi = self.model.jnt_range[self.ids[:, :2]].transpose(2, 0, 1)
        self.limits = np.deg2rad([[6., 7.]] + [[4., 11.]] * 4)
        self.mobility = np.array([[.7, .7]] + [[.18, 1.]] * 4)
        radii = np.array([1.1, 1., 1., .98, .94])[:, None] * _RADIUS
        self.clearance = radii[_LEFT, :, None] + radii[_RIGHT, None, :]

    def _palm(self, points, source):
        # A rounded volar pad in the model palm frame. Taper the clearance
        # toward the edges so an extended finger can pass beside the palm.
        # Only ease proximal flexion on tucked fingertips, never the thumb.
        d = self.state
        tips = points[1:, -1]
        x, y, z = ((tips - self.origin) @ self.basis).T
        edge = np.minimum.reduce((x - 10., 88. - x, y + 39., 29. - y))
        depth = np.minimum(z + 31., edge)
        active = np.flatnonzero((depth > .04) & (z < 0))
        if not len(active):
            return False
        joints = self.ids[active + 1][:, [0, 2]]
        addresses = self.groups[active + 1][:, [0, 2]]
        lever = tips[active, None] - d.xanchor[joints] * 1000
        grad = np.maximum(0., np.cross(d.xaxis[joints], lever) @ self.basis[:, 2])
        step = depth[active, None] * grad / (1. + (grad**2).sum(axis=1, keepdims=True))
        lower = np.maximum(self.model.jnt_range[joints, 0], source[addresses] - np.deg2rad([4., 8.]))
        d.qpos[addresses] = np.maximum(lower, d.qpos[addresses] - step)
        return True

    def project(self, source):
        d = self.state
        d.qpos[self.groups] = source[self.groups]
        origin = source[self.joints]
        lower = np.maximum(self.lo - origin, -self.limits)
        upper = np.minimum(self.hi - origin, self.limits)
        change = np.zeros_like(origin)
        for _ in range(5):
            d.qpos[self.joints] = origin + change
            mj.mj_kinematics(self.model, d)
            anchors = d.xanchor[self.anchors] * 1000
            points = np.concatenate((anchors, d.site_xpos[self.tips, None] * 1000), axis=1)
            if self._palm(points, source):
                change[:] = d.qpos[self.joints] - origin
                mj.mj_kinematics(self.model, d)
                anchors = d.xanchor[self.anchors] * 1000
                points = np.concatenate((anchors, d.site_xpos[self.tips, None] * 1000), axis=1)
            centers = _BLEND @ points
            # Use every cross-digit sample pair, including thumb opposition.
            flat = centers.reshape(-1, 3)
            distances = cdist(flat, flat).reshape(5, _N, 5, _N)
            overlap = self.clearance - distances[_LEFT, :, _RIGHT, :]
            worst = overlap.reshape(len(_LEFT), -1).argmax(axis=1)
            rows = np.flatnonzero(overlap.max(axis=(1, 2)) > .04)
            if not len(rows):
                break
            left, right = _LEFT[rows], _RIGHT[rows]
            i, j = np.divmod(worst[rows], _N)
            u, v = centers[left, i], centers[right, j]
            normal = u - v
            # Prefer the anatomical order when two estimated fingers have
            # already crossed. The thumb is free to oppose from either side.
            across = anchors[1, 0] - anchors[4, 0]
            across /= np.linalg.norm(across)
            normal += ((left != 0) * np.maximum(0., 4. - normal @ across))[:, None] * across
            normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=1, keepdims=True))
            # Analytic hinge Jacobians, projected onto each contact normal.
            pairs = np.stack((left, right), axis=1)
            joints = self.ids[pairs, :2]
            lever = np.stack((u, v), axis=1)[:, :, None, :] - d.xanchor[joints] * 1000
            derivative = np.cross(d.xaxis[joints], lever)
            jac = np.einsum("nijk,nk->nij", derivative, normal)
            jac[:, 1] *= -1
            # Project the most penetrating constraint for each digit pair,
            # accounting for corrections already made to shared digits.
            previous = change.copy()
            for k, pair in enumerate(pairs):
                grad = jac[k]
                deficit = overlap[rows[k], i[k], j[k]] - np.sum(grad * (change[pair] - previous[pair]))
                if deficit <= 0:
                    continue
                step = self.mobility[pair] * grad
                # Redistribute motion when an optical fit is at a hard stop.
                step[(change[pair] <= lower[pair]) & (step < 0)] = 0.
                step[(change[pair] >= upper[pair]) & (step > 0)] = 0.
                change[pair] += deficit * step / (1. + np.sum(step * grad))
                change[pair] = np.clip(change[pair], lower[pair], upper[pair])
        result = source.copy()
        result[self.joints] = origin + change
        result[self.groups[1:, 2]] = d.qpos[self.groups[1:, 2]]
        return result


def constrain_sequence(pose, poses):
    """Post-fit contact constraints with exact holds on repeated hand poses."""
    solver = FingerContact(pose)
    raw = np.asarray(poses, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != pose.model.nq or not np.isfinite(raw).all():
        raise ValueError("Expected finite, complete joint poses")
    digits = raw[:, solver.groups]
    if (digits < pose.lo[solver.groups] - 1e-7).any() or (digits > pose.hi[solver.groups] + 1e-7).any():
        raise ValueError("Input digits exceed model joint limits")
    result = raw.copy()
    for i, row in enumerate(raw):
        if i and np.array_equal(row[solver.groups], raw[i-1, solver.groups]):
            result[i, solver.groups] = result[i-1, solver.groups]
        else:
            result[i] = solver.project(row)
    return result
