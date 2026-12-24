"""Offline interpolation of a bounded hand blackout using two visible flanks.

Fit on a separate, regularly sampled recording. Each landmark uses its own
motion but shares the same scalar regression across landmarks and XYZ axes.
All coordinates are metres in one Cartesian frame. Missing points are NaN.
"""

from dataclasses import dataclass

import numpy as np


def _points(points_m):
    p = np.asarray(points_m, dtype=float)
    if p.ndim != 3 or p.shape[1:] != (21, 3) or np.isinf(p).any():
        raise ValueError("Expected frames x 21 x 3 hand positions in metres")
    return np.where(np.isfinite(p).all(-1, keepdims=True), p, np.nan)


def _period(seconds, length):
    t = np.asarray(seconds, dtype=float)
    if t.shape != (length,) or length < 2 or not np.isfinite(t).all():
        raise ValueError("Expected one timestamp in seconds per frame")
    dt = np.diff(t)
    period = np.median(dt)
    if period <= 0 or not np.allclose(dt, period, rtol=.1, atol=0):
        raise ValueError("Split missing or irregular frames before fitting")
    return period


def _basis(left, right):
    """Vector terms even and odd under time reversal. Flanks start at anchors."""
    def norm(x):
        return np.linalg.norm(x, axis=-1, keepdims=True)

    span = right[:, :1] - left[:, :1]
    # Missing context supplies no velocity evidence. Never substitute an anchor.
    a, b = (np.nan_to_num(f[:, :1] - f[:, [1, 3, 8]]) for f in (left, right))
    da, db, distance = norm(a), norm(b), norm(span)
    floor = .005  # Stabilize speed ratios and directions near stationary poses.
    scale = floor + distance + da + db
    approach = (a * span).sum(-1, keepdims=True) / ((da + floor) * (distance + floor))
    departure = -(b * span).sum(-1, keepdims=True) / ((db + floor) * (distance + floor))
    even = np.concatenate([
        a + b, span * (da - db) / scale, span * (approach - departure),
        (a + b) * distance / scale, a * approach + b * departure,
    ], axis=1)
    odd = np.concatenate([
        span, a - b, span * (approach + departure),
        (a - b) * distance / scale, a * approach - b * departure,
    ], axis=1)
    return even, odd


@dataclass(frozen=True)
class GapMotion:
    frames: int
    period_s: float
    even: np.ndarray
    odd: np.ndarray

    @classmethod
    def fit(cls, points_m, seconds, frames):
        """Learn duration-specific ridge coefficients on one source take."""
        p = _points(points_m)
        period = _period(seconds, len(p))
        if not isinstance(frames, (int, np.integer)) or not 1 <= frames <= len(p) - 18:
            raise ValueError("Need a positive gap and nine visible frames per side")
        t = np.asarray(seconds, dtype=float)
        first = np.arange(8, len(p) - frames - 9, 4)
        last = first + frames + 1
        left, right = [
            p[index[:, None] + sign * np.arange(9)].transpose(0, 2, 1, 3).reshape(-1, 9, 3)
            for index, sign in ((first, -1), (last, 1))
        ]
        even, odd = _basis(left, right)
        width = even.shape[1] + odd.shape[1]
        gram = np.zeros((width, width))
        rhs = np.zeros(width)
        count = 0
        for step in np.unique(np.rint(np.linspace(1, frames, 6)).astype(int)):
            u = np.repeat((t[first + step] - t[first]) / (t[last] - t[first]), 21)[:, None]
            line = left[:, 0] + u * (right[:, 0] - left[:, 0])
            residual = p[first + step].reshape(-1, 3) - line
            valid = np.isfinite(residual).all(1)
            count += valid.sum()
            phase = (2 * u[valid] - 1)[..., None]
            design = np.concatenate([even[valid], odd[valid] * phase], axis=1)
            design *= (4 * u[valid] * (1 - u[valid]))[..., None]
            x = design.transpose(0, 2, 1).reshape(-1, width)
            gram += x.T @ x
            rhs += x.T @ residual[valid].ravel()
        if count < 100:
            raise ValueError("Insufficient finite training observations")
        gram.flat[::width + 1] += .05 * gram.diagonal() + 1e-9
        weights = np.linalg.solve(gram, rhs)
        return cls(frames, period, weights[:even.shape[1]], weights[even.shape[1]:])

    def predict(self, before_m, after_m, seconds):
        """Both flanks in chronological order. Times include both flanks and gap."""
        before, after = _points(before_m), _points(after_m)
        if len(before) != 9 or len(after) != 9:
            raise ValueError("Pass exactly nine frames before and after the gap")
        period = _period(seconds, self.frames + 18)
        if not np.isclose(period, self.period_s, rtol=.05, atol=0):
            raise ValueError("Frame rate differs from training")
        t = np.asarray(seconds, dtype=float)
        u = ((t[9:-9] - t[8]) / (t[-9] - t[8]))[:, None, None]
        even, odd = _basis(before[::-1].transpose(1, 0, 2), after.transpose(1, 0, 2))
        offset = np.einsum("nfc,f->nc", even, self.even)
        skew = np.einsum("nfc,f->nc", odd, self.odd)
        line = before[-1] + u * (after[0] - before[-1])
        return line + 4 * u * (1 - u) * (offset + (2 * u - 1) * skew)
