"""Check joint-space collision handling independently of viewer smoothing."""

import numpy as np
import pytest
from pathlib import Path

mj = pytest.importorskip("mujoco")
pytest.importorskip("myo_sim")

from pose_studio.finger_contact import constrain_sequence
from pose_studio.live_pose_models import PoseModel


@pytest.fixture(scope="module")
def pose():
    return PoseModel("myoarm")


def test_bilateral_contact_without_feedback(monkeypatch):
    import myo_sim

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from pose_stream import UpperBodyFit

    model, data = myo_sim.load("myofullbody")
    fit = UpperBodyFit(model, finger_contact=True)
    monkeypatch.setattr(fit, "_fit", lambda *args: None)
    for solver in fit.contacts.values():
        fit.target[solver.groups[2:4, 1]] = np.deg2rad([-12., 12.])
    raw = fit.target.copy()
    fit.update(None)
    np.testing.assert_array_equal(fit.target, raw)
    assert set(fit.contacts) == {"l", "r"}
    for solver in fit.contacts.values():
        gaps = []
        for q in (raw, fit.output):
            data.qpos[:] = q
            mj.mj_kinematics(model, data)
            a, b = data.xanchor[solver.anchors[2:4, 1]]
            gaps.append(np.linalg.norm(a - b))
        assert gaps[0] < .010 and gaps[1] > .012
    held = fit.output.copy()
    fit.update(None)
    np.testing.assert_array_equal(fit.output, held)
    fit.reset()
    np.testing.assert_array_equal(fit.output, fit.rest)
    assert not np.array_equal(held, fit.rest)


def points(pose, q):
    state = mj.MjData(pose.model)
    state.qpos[:] = q
    mj.mj_kinematics(pose.model, state)
    return pose.world_points(state)[1:].reshape(5, 4, 3)


def test_contact_projects_in_joint_space_preserving_holds_and_lengths(pose):
    groups = np.array(pose.groups)
    squeeze = pose.base.copy()
    squeeze[groups[2:4, 1]] = np.deg2rad([-12., 12.])
    raw = np.stack((pose.base, squeeze, squeeze, pose.base))
    before = raw.copy()
    state = pose.data.qpos.copy()
    result = constrain_sequence(pose, raw)
    np.testing.assert_array_equal(raw, before)
    np.testing.assert_array_equal(pose.data.qpos, state)
    np.testing.assert_array_equal(result[0], pose.base)
    np.testing.assert_array_equal(result[0], result[-1])
    np.testing.assert_array_equal(result[1], result[2])
    np.testing.assert_array_equal(result[1], constrain_sequence(pose, [squeeze])[0])
    untouched = np.setdiff1d(np.arange(pose.model.nq), groups[:, :3])
    np.testing.assert_array_equal(result[:, untouched], raw[:, untouched])
    a, b = points(pose, raw[1]), points(pose, result[1])
    assert np.linalg.norm(a[2, 1] - a[3, 1]) < .010
    assert np.linalg.norm(b[2, 1] - b[3, 1]) > .012
    np.testing.assert_allclose(np.linalg.norm(np.diff(a, axis=1), axis=-1),
                               np.linalg.norm(np.diff(b, axis=1), axis=-1), atol=1e-9)


def test_tucked_tips_and_bounds(pose):
    groups = np.array(pose.groups)
    fist = pose.base.copy()
    fist[groups[1:, 0]] = 1.56
    fist[groups[1:, 2]] = 1.56
    fist[groups[1:, 3]] = 1.15
    rng = np.random.default_rng(121)
    raw = np.tile(fist, (80, 1))
    raw[1:, groups] = rng.uniform(pose.lo[groups], pose.hi[groups], (79, 5, 4))
    result = constrain_sequence(pose, raw)
    assert np.all(result[:, groups] >= pose.lo[groups] - 1e-9)
    assert np.all(result[:, groups] <= pose.hi[groups] + 1e-9)
    assert np.max(np.abs(result - raw)) <= np.deg2rad(11.) + 1e-9
    normal = pose.digit_basis[:, 2]
    assert np.all((points(pose, result[0]) - points(pose, fist))[1:, -1] @ normal < 0.)
    raw[1, groups[1, 0]] = 9.
    with pytest.raises(ValueError, match="joint limits"):
        constrain_sequence(pose, raw)
    raw[1, groups[1, 0]] = np.nan
    with pytest.raises(ValueError, match="finite"):
        constrain_sequence(pose, raw)
