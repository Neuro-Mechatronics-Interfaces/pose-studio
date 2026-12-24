from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from pose_studio.gap_motion import GapMotion


def example():
    rng = np.random.default_rng(41)
    source = rng.normal(0, .004, (100, 21, 3)).cumsum(0)
    track = rng.normal(0, .004, (32, 21, 3)).cumsum(0)
    times = np.arange(len(track)) / 50
    return GapMotion.fit(source, np.arange(100) / 50, 14), track, times


def test_frame_change_and_time_reversal():
    model, p, t = example()
    t[11:18] += .001
    result = model.predict(p[:9], p[-9:], t)
    assert result.shape == (14, 21, 3)
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = p @ rotation + 2
    np.testing.assert_allclose(model.predict(moved[:9], moved[-9:], t), result @ rotation + 2)
    np.testing.assert_allclose(model.predict(p[::-1][:9], p[::-1][-9:], -t[::-1]), result[::-1])


def test_masks_stationary_and_no_hidden_observations():
    model, p, t = example()
    p[:, 2] = [.01, .02, .03]
    p[8, 4] = np.nan
    p[-9, 12] = np.nan
    p[0, 5] = np.nan
    before = model.predict(p[:9], p[-9:], t)
    assert np.isnan(before[:, [4, 12]]).all()
    assert np.isfinite(before[:, 5]).all()
    np.testing.assert_allclose(before[:, 2], p[9:-9, 2])
    p[9:-9] = 999
    np.testing.assert_array_equal(before, model.predict(p[:9], p[-9:], t))


def test_invalid_tracks_timing_and_context():
    model, p, t = example()
    with pytest.raises(ValueError, match="Frame rate"):
        model.predict(p[:9], p[-9:], t * 2)
    with pytest.raises(ValueError, match="nine"):
        model.predict(p[:8], p[-9:], t)
    with pytest.raises(ValueError, match="Insufficient"):
        GapMotion.fit(p * np.nan, t, 5)
    with pytest.raises(ValueError, match="21"):
        GapMotion.fit(p[:, :5], t, 5)
    t[15] = t[14]
    with pytest.raises(ValueError, match="irregular"):
        GapMotion.fit(p, t, 5)


def test_archive_residual_and_hidden_labels():
    script = run_path(str(Path(__file__).parents[1] / "scripts" / "evaluate_gap_motion.py"))
    model, p, t = example()
    at = np.arange(9, 23)
    saved = np.zeros((14, 21, 4, 3))
    saved[:, :, 2] = .003
    z = dict(at=at, left=at * 0 + 8, right=at * 0 + 23, seconds=t[at],
             methods=["linear", "geometry", "assisted", "shifted"], trained=np.ones(21),
             predicted_m=saved)
    predictions = script["predict"](model, p, t, z)
    p[at] = np.nan
    retry = script["predict"](model, p, t, z)
    np.testing.assert_allclose(predictions["motion_emg"], retry["motion"] + .003)
    np.testing.assert_allclose(predictions["motion_shifted"], retry["motion"])
    z["right"][2] += 1
    with pytest.raises(ValueError, match="windows"):
        script["predict"](model, p, t, z)
