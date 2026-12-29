import json

import numpy as np
import pytest

from pose_studio.causal_bend import BendDecoder, bends_deg, trailing_features
from pose_studio.study import _recording, build, main
from pose_studio.study_hand import HandScale, complete_hand, select_replay, train_gaps


def example():
    rng = np.random.default_rng(23)
    t = np.arange(130)/50
    x = np.broadcast_to(rng.normal(size=(21, 3))*.02, (len(t), 21, 3)).copy()
    x += t[:, None, None]*.03
    used = np.ones((len(t), 4, 21), bool)
    return t, x, used


def test_calibration_counts_shared_camera_views():
    _, x, used = example()
    # Both endpoints have three views but only two in common after frame 40.
    used[40:, 0, 0] = False
    used[40:, 1, 1] = False
    x[40:, 1, 0] += .03
    scale = HandScale.fit(x, used)
    assert scale.samples[0] == 40 and scale.min_views[0] == 3
    assert scale.length_m[0] == pytest.approx(np.linalg.norm(x[0, 1] - x[0, 0]))
    used[39] = used[40]
    scale = HandScale.fit(x, used)
    assert scale.samples[0] == len(x) and scale.min_views[0] == 2


def test_calibration_rejects_mixed_subjects_and_nonoptical_inputs(tmp_path):
    t, x, used = example()
    entry = {"poses": "poses.npz"}
    ids = np.ones(len(t), int)
    ids[-1] = 2
    np.savez(tmp_path / "poses.npz", xyz=x, sdk=np.arange(len(t)), subjects=ids, times=t, used=used)
    with pytest.raises(ValueError, match="subject"):
        _recording(tmp_path, entry, ())
    used[10, 1:, 0] = False
    np.savez(tmp_path / "poses.npz", xyz=x, sdk=np.arange(len(t)), times=t, used=used)
    with pytest.raises(ValueError, match="multiview"):
        _recording(tmp_path, entry, ())


def test_clock_bounds_include_trailing_rms_window(tmp_path):
    t, x, used = example()
    np.savez(tmp_path / "poses.npz", xyz=x, sdk=np.arange(len(t)), times=t, used=used)
    times = np.arange(260)/100
    np.savez(tmp_path / "emg.npz", time_s=times, rms_uv=np.ones((260, 1)), channels=["A-000"])
    entry = {"poses": "poses.npz", "emg": {"file": "emg.npz", "window_ms": 100,
                                           "anchors_s": [[.5, .5], [2., 2.]]}}
    f = _recording(tmp_path, entry, ["A"])["features"]
    assert np.isnan(f[t < .76]).any(axis=1).all()
    assert np.isfinite(f[(t > .77) & (t <= 2.)]).all()
    assert np.isnan(f[t > 2.]).all()


def test_short_gaps_preserve_observations_and_camera_priority():
    t, x, used = example()
    models = train_gaps(x, t)
    raw = x.copy()
    raw[:4, 8] = np.nan
    raw[30:38, 4:6] = np.nan
    raw[45:61, 8] = np.nan
    raw[-4:, 8] = np.nan
    cam = np.full_like(x, np.nan)
    cam[34, 4] = x[34, 4]+.001
    cam[52, 8] = x[52, 8]
    scale = HandScale.fit(raw, used)
    result = complete_hand(raw, t, models, scale, camera_fit_m=cam)
    known = np.isfinite(raw[..., 0])
    np.testing.assert_array_equal(result.xyz_m[known], raw[known])
    assert (result.source[known] == 1).all()
    assert result.source[34, 4] == 2 and result.source[52, 8] == 2
    assert result.source[30, 4] == 3 and result.gap_frames[30, 4] == 8
    assert not result.source[45:52, 8].any()
    assert not result.source[:4, 8].any() and not result.source[-4:, 8].any()
    assert np.isnan(raw[34, 4]).all()
    assert (scale.min_views == 3).all()
    with pytest.raises(ValueError, match="Insufficient"):
        HandScale.fit(raw, used[:, :1])


def test_no_future_emg_or_stale_values():
    times = np.arange(100)/100
    x = np.arange(200.).reshape(100, 2)
    before = trailing_features(times, x, times)
    x[61:] += 900.
    after = trailing_features(times, x, times)
    np.testing.assert_array_equal(before[:61], after[:61])
    assert np.isnan(before[0, -1])
    assert np.isnan(trailing_features(times, x, [2.])).all()
    with pytest.raises(ValueError, match="causal"):
        trailing_features(times, x, times, lags=(-.1,))
    features = np.ones((60, 2))
    features[:, 1] = np.arange(60)
    targets = np.tile(features[:, 1:2], (1, 5))
    targets[:4, 0] = np.nan
    decoder = BendDecoder.fit(features, targets, ["A", "B"])
    assert decoder.samples.tolist() == [56, 60, 60, 60, 60]
    assert np.isfinite(decoder.predict(features, ["A", "B"])).all()
    with pytest.raises(ValueError, match="channels"):
        decoder.predict(features, ["B", "A"])


def test_study_archive_guardrails(tmp_path):
    t, x, used = example()
    takes = []
    for k in (0, 1):
        np.savez(tmp_path / f"{k}.npz", xyz=x+k, sdk=np.arange(len(t)), times=t, used=used)
        np.savez(tmp_path / f"emg{k}.npz", time_s=t, rms_uv=np.ones((len(t), 2)),
                 channels=["A-000", "D-000"])
        takes.append(dict(poses=f"{k}.npz", side="right", videos=[f"{k}.avi"],
                          emg=dict(file=f"emg{k}.npz", anchors_s=[[0., 0.], [3., 3.]])))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(takes=takes + [dict(takes[0], poses="copy.npz")])))
    with pytest.raises(ValueError, match="distinct"):
        build(manifest, 0, 2)
    with pytest.raises(ValueError, match="Unknown recording port"):
        build(manifest, 0, 1, ports=["B"])
    np.savez(tmp_path / "cam.npz", sdk=np.arange(len(t))+1, estimate=x)
    with pytest.raises(ValueError, match="frame IDs"):
        build(manifest, 0, 1, camera_fit=tmp_path / "cam.npz")
    path = tmp_path / "study.npz"
    args = [str(manifest), "--train", "0", "--test", "1", "--port", "A", "--output", str(path)]
    main(args)
    with np.load(path, allow_pickle=False) as z:
        assert z["channels"].tolist() == ["A-000"]
        assert (z["source"] == 1).all()
        np.testing.assert_allclose(z["bend_optical_deg"], bends_deg(x+1))
        assert np.isnan(z["bend_emg_deg"][0]).all()
        assert np.isfinite(z["bend_emg_deg"][-1]).all()
    with pytest.raises(SystemExit):
        main(args)


def test_replay_selection_does_not_jump_or_add_crossings():
    tips = np.zeros((24, 2, 5, 3))
    digits = np.tile([3, 5], (24, 1))
    pairs = np.zeros((24, 2), int)
    pairs[15, 1] = 1
    selected = select_replay(tips, digits, pairs)
    assert selected[15] == 0 and selected[0] == selected[-1] == 1
    tips[:, 1] += 20
    assert not select_replay(tips, digits, pairs).any()
    tips[:] = 0
    digits[15] = 0
    assert select_replay(tips, digits, pairs)[14] == 0
    pairs[1] = -1
    with pytest.raises(ValueError, match="crossing"):
        select_replay(tips, digits, pairs)
