"""Offline hand tracks with explicit optical, camera-fit and interpolation masks."""

from dataclasses import dataclass

import numpy as np

from .gap_motion import GapMotion, _period, _points


# Wrist to each digit, phalanges and across-palm span.
EDGES = np.array([(a, b) for root in range(1, 21, 4)
                  for a, b in zip((0, root, root+1, root+2), range(root, root+4))]
                 + [(5, 17)])
MISSING, OPTICAL, CAMERA_FIT, INTERPOLATED = range(4)


@dataclass(frozen=True)
class HandScale:
    length_m: np.ndarray
    mad_m: np.ndarray
    samples: np.ndarray
    min_views: np.ndarray

    @classmethod
    def fit(cls, xyz_m, used):
        """Per-edge proxy from multiview landmarks, never from modeled points."""
        x = _points(xyz_m)
        mask = np.asarray(used)
        if (mask.ndim != 3 or mask.shape[::2] != (len(x), 21)
                or mask.dtype != bool):
            raise ValueError("Expected boolean frame x camera x landmark membership")
        a, b = EDGES.T
        length = np.linalg.norm(x[:, a] - x[:, b], axis=-1)
        valid = np.isfinite(length) & (length > .001) & (length < .2)
        # Count only cameras that contributed to both endpoints of this edge.
        support = (mask[:, :, a] & mask[:, :, b]).sum(1)
        views = np.where(((support >= 3) & valid).sum(0) >= 40, 3, 2)
        good = valid & (support >= views)
        if np.any(good.sum(0) < 20):
            raise ValueError("Insufficient multiview samples for hand calibration")
        length = np.where(good, length, np.nan)
        center = np.nanmedian(length, axis=0)
        return cls(center, np.nanmedian(abs(length-center), axis=0), good.sum(0), views)

    def conflicts(self, points):
        """Flag gross deviations, never rescale or discard a measured landmark."""
        a, b = EDGES.T
        length = np.linalg.norm(points[:, a] - points[:, b], axis=-1)
        bad = abs(length - self.length_m) > np.maximum(5*self.mad_m, .35*self.length_m)
        mask = np.zeros(points.shape[:2], bool)
        for edge, (i, j) in enumerate(EDGES):
            mask[:, i] |= bad[:, edge]
            mask[:, j] |= bad[:, edge]
        return mask


@dataclass(frozen=True)
class StudyHand:
    xyz_m: np.ndarray
    source: np.ndarray
    gap_frames: np.ndarray
    conflict: np.ndarray


def complete_hand(xyz_m, seconds, models, scale, *, camera_fit_m=None, max_gap_s=.30):
    """Fill only short, independently bracketed gaps. Never chain predictions.

    models maps missing-frame count to GapMotion fitted on a separate take.
    Camera-supported estimates have precedence but cannot serve as anchors.
    """
    raw = _points(xyz_m)
    t = np.asarray(seconds, float)
    period = _period(t, len(raw))
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Need a positive gap limit")
    observed = np.isfinite(raw[..., 0])
    source = observed.astype(np.uint8)
    output = raw.copy()
    if camera_fit_m is not None:
        estimate = _points(camera_fit_m)
        if estimate.shape != raw.shape:
            raise ValueError("Mismatched camera-fit timeline")
        use = np.isfinite(estimate[..., 0]) & ~observed
        output[use] = estimate[use]
        source[use] = CAMERA_FIT
    gaps = np.zeros_like(source, dtype=np.int32)
    windows = {}
    for j, visible in enumerate(observed.T):
        anchors = np.flatnonzero(visible)
        for i, last in zip(anchors[:-1], anchors[1:]):
            n = last-i-1
            if not n:
                continue
            gaps[i+1:last, j] = n
            if (i < 8 or last+9 > len(t) or n not in models
                    or n*period > max_gap_s + .001*period):
                continue
            windows.setdefault((i, last), []).append(j)
    for (i, last), joints in windows.items():
        n = last-i-1
        model = models[n]
        if model.frames != n:
            raise ValueError("Mismatched gap model")
        prediction = model.predict(raw[i-8:i+1], raw[last:last+9], t[i-8:last+9])
        rows, cols = np.where(source[i+1:last, joints] == MISSING)
        targets = np.asarray(joints)[cols]
        output[i+1+rows, targets] = prediction[rows, targets]
        source[i+1+rows, targets] = INTERPOLATED
    conflict = scale.conflicts(output)
    reject = conflict & (source == INTERPOLATED)
    output[reject] = np.nan
    source[reject] = MISSING
    return StudyHand(output, source, gaps, conflict)


def train_gaps(xyz_m, seconds, max_gap_s=.30):
    period = _period(seconds, len(xyz_m))
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("Need a positive gap limit")
    return {n: GapMotion.fit(xyz_m, seconds, n)
            for n in range(1, int(max_gap_s/period + .001)+1)}


def select_replay(tips_mm, accepted, crossings):
    """Choose whole poses offline from a reference and a recovery track.

    Each row is one frame, with reference first. Counts must come from the
    same skin and contact settings. Never mix joints or change evidence masks.
    """
    tips = np.asarray(tips_mm, float)
    digits, pairs = np.asarray(accepted), np.asarray(crossings)
    if (tips.ndim != 4 or tips.shape[1:] != (2, 5, 3) or len(tips) == 0
            or not np.isfinite(tips).all() or digits.shape != tips.shape[:2]
            or pairs.shape != digits.shape or not np.issubdtype(digits.dtype, np.integer)
            or not np.issubdtype(pairs.dtype, np.integer) or (pairs < 0).any()
            or (digits < 0).any() or (digits > 5).any()):
        raise ValueError("Need two synchronized fingertip tracks, digit and crossing counts")
    # No frame may have more intersections than the reference. Prefer more
    # accepted digits, fewer contacts and long runs from one source.
    cost = (5. - digits) + .4*np.log1p(pairs)
    cost[pairs[:, 1] > pairs[:, 0], 1] = np.inf
    step = np.linalg.norm(tips[1:, None] - tips[:-1, :, None], axis=-1).max(-1)
    limit = np.maximum(step[:, 0, 0], step[:, 1, 1]) + 1.
    transition = .02*step
    for a, b in ((0, 1), (1, 0)):
        blocked = (digits[1:, b] == 0) | (step[:, a, b] > limit)
        transition[:, a, b] = np.where(blocked, np.inf, transition[:, a, b]+2.)
    parent = np.zeros_like(cost, dtype=int)
    for i in range(1, len(cost)):
        options = cost[i-1, :, None] + transition[i-1]
        parent[i] = options.argmin(axis=0)
        cost[i] += options.min(axis=0)
    selected = np.empty(len(cost), dtype=int)
    selected[-1] = cost[-1].argmin()
    for i in range(len(cost)-1, 0, -1):
        selected[i-1] = parent[i, selected[i]]
    return selected
