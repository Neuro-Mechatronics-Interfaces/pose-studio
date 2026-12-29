"""Past-only EMG estimators for five unsigned optical finger bends in degrees.

Input envelopes must themselves be causal and timestamped at window completion.
No optical filtering, interpolation or alignment fit is performed here.
"""

from dataclasses import dataclass

import numpy as np


def bends_deg(xyz_m):
    """Thumb IP and four finger PIP direction changes, NaN when unsupported."""
    x = np.asarray(xyz_m, float)
    if x.ndim != 3 or x.shape[1:] != (21, 3):
        raise ValueError("Expected frames x 21 x 3 optical landmarks")
    joints = np.array([3, 6, 10, 14, 18])
    a, b = x[:, joints]-x[:, joints-1], x[:, joints+1]-x[:, joints]
    size = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    cos = (a*b).sum(-1)/np.where(size > 1.e-8, size, np.nan)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def trailing_features(seconds, rms_uv, query_s, *, lags=(0., .08, .16), max_age_s=.015):
    """Select only completed envelope rows. Never interpolate across signal gaps."""
    t, rms, q, delay = (np.asarray(a, float) for a in (seconds, rms_uv, query_s, lags))
    if (t.ndim != 1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or rms.ndim != 2 or rms.shape[0] != len(t) or not rms.shape[1]
            or np.any(rms < 0) or np.isinf(rms).any()):
        raise ValueError("Need increasing timestamps and nonnegative RMS or NaN")
    if (q.ndim != 1 or delay.ndim != 1 or not len(delay) or not np.isfinite(q).all()
            or not np.isfinite(delay).all() or np.any(delay < 0)
            or not np.isfinite(max_age_s) or max_age_s <= 0):
        raise ValueError("Need finite query times and causal lags")
    dates = q[:, None]-delay
    idx = np.searchsorted(t, dates, side="right")-1
    picked = np.log1p(rms[idx.clip(0)])
    picked[(idx < 0) | (dates-t[idx] > max_age_s)] = np.nan
    return picked.reshape(len(q), len(delay)*rms.shape[1])


def _channels(names):
    order = tuple(names)
    if (not order or any(not isinstance(i, str) or not i.strip() for i in order)
            or len(set(order)) != len(order)):
        raise ValueError("Supply unique recording channel IDs")
    return order


@dataclass(frozen=True)
class BendDecoder:
    """Ridge transfer baseline. Fit one model per digit on a separate recording."""
    channels: tuple
    mean: np.ndarray
    sd: np.ndarray
    center: np.ndarray
    weights: np.ndarray
    samples: np.ndarray

    @classmethod
    def fit(cls, features, targets_deg, channels, *, penalty=.5):
        x, y = np.asarray(features, float), np.asarray(targets_deg, float)
        names = _channels(channels)
        if (x.ndim != 2 or not x.shape[1] or x.shape[1] % len(names)
                or y.shape != (len(x), 5) or not np.isfinite(penalty) or penalty <= 0):
            raise ValueError("Invalid EMG design, bend targets or penalty")
        keep = np.isfinite(x).all(1)
        valid = keep[:, None] & np.isfinite(y)
        if np.min(valid.sum(0)) < 30:
            raise ValueError("Insufficient paired bend and EMG observations")
        mean = x[keep].mean(0)
        sd = x[keep].std(0).clip(.05)
        w, center = [], []
        for target, use in zip(y.T, valid.T):
            a = (x[use]-mean)/sd
            b = target[use]
            a0 = a.mean(0)
            a -= a0
            gram = a.T @ a
            gram.flat[::len(gram)+1] += penalty*len(a)
            weights = np.linalg.solve(gram, a.T @ (b-b.mean()))
            w.append(weights)
            center.append(b.mean()-a0 @ weights)
        return cls(names, mean, sd, np.array(center), np.stack(w, axis=1), valid.sum(0))

    def predict(self, features, channels):
        x = np.asarray(features, float)
        if _channels(channels) != self.channels or x.ndim != 2 or x.shape[1] != len(self.mean):
            raise ValueError("EMG channels or feature layout changed")
        return ((x-self.mean)/self.sd) @ self.weights + self.center
