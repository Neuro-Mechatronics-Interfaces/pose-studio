"""Skinning weights shared by the Studio body surfaces. Units are metres."""
import numpy as np


def elbow_weights(vertices, weights, tracks, side, target):
    """Spread flexion over the elbow instead of folding one narrow ring of skin."""
    upper, lower, hand = ("humerus"+side, "ulna"+side, "lunate"+side)
    h, u = tracks.index(upper), tracks.index(lower)
    arm = target(lower) - target(upper)
    forearm = target(hand) - target(lower)
    a, b = np.linalg.norm(arm), np.linalg.norm(forearm)
    if min(a, b) < .01:
        raise ValueError("Degenerate elbow binding")
    axis = arm/a + forearm/b
    if np.linalg.norm(axis) < 1e-6:
        raise ValueError("Folded elbow bind pose")
    distance = (vertices - target(lower)) @ (axis / np.linalg.norm(axis))
    width = .35 * min(a, b)
    combined = weights[:, h] + weights[:, u]
    use = (abs(distance) < 1.1*width) & (combined > .99)
    t = np.clip(.5 + .5*distance[use]/width, 0, 1)
    weights[use, u] = combined[use] * t*t*(3 - 2*t)
    weights[use, h] = combined[use] - weights[use, u]
