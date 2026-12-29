"""Offline checks for GNM asset handling, surface transfer and facial motion."""
import base64
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from pose_studio import gnm, gnm_head
from pose_studio.face_grids import FaceGrid, grid_pitch_error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from anatomy_blend import elbow_weights
from anatomy_gnm import (arm_cut, blend_knuckles, fit_sleeve_radius, project,
                         rebind, relax_registration, unpack)


def pack(array):
    return base64.b64encode(np.asarray(array, "<f4").tobytes()).decode()


def test_assets_are_opt_in_and_verified(tmp_path, monkeypatch):
    monkeypatch.setattr(gnm, "urlopen", lambda *a, **kw: pytest.fail("Unexpected network access"))
    with pytest.raises(FileNotFoundError):
        gnm.load(tmp_path, "body")
    with pytest.raises(ValueError):
        gnm.asset(tmp_path, "../body")
    path = gnm.asset(tmp_path, "body")
    path.parent.mkdir(parents=True)
    path.write_bytes(b"invalid")
    for action in (gnm.load, gnm.install):
        with pytest.raises(ValueError, match="SHA-256"):
            action(tmp_path, "body")
    assert path.read_bytes() == b"invalid"


def test_eye_frame_is_rigid_and_scale_invariant():
    p = np.zeros((478, 3))
    p[33, 0], p[263, 0], p[10, 1] = -1, 1, 1
    p[4, 2] = .6
    rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    local, frame = gnm_head.face_frame(2 * p @ rot.T + 5)
    np.testing.assert_allclose(frame, rot)
    np.testing.assert_allclose(local, p / 2)
    for bad in (np.zeros_like(p), p * [1, 0, 1], p + np.nan):
        with pytest.raises(ValueError):
            gnm_head.face_frame(bad)


def test_expression_respects_missing_frames():
    sample = np.zeros((3, 478, 3))
    sample[1, 14, 1] = -.4
    sample[2] = 10000
    result = gnm_head.coefficients(sample, np.array([True, True, False]))
    assert result.shape == (3, len(gnm_head.CONTROLS))
    assert result[1, 0] > result[0, 0]
    assert not result[2].any()
    assert np.all((result >= 0) & (result <= 1))


def test_rigid_fallback_preserves_pitch():
    spec = FaceGrid("sample", 2, 3, 4., 6.)
    rest = np.column_stack((spec.centers_mm, np.zeros(6)))
    fixes = list(gnm_head.pitch_corrections(rest, rest[None], [[0.], [.5]], spec))
    assert len(fixes) == 1
    i, points, gap = fixes[0]
    assert i == 1 and gap > 0 and grid_pitch_error(points, spec) < 1e-6


def test_local_pitch_threshold_does_not_snap_whole_grid():
    spec = FaceGrid("sample", 4, 5, 4., 6.)
    rest = np.column_stack((spec.centers_mm, np.zeros(20)))
    changes = np.zeros((1, 20, 3))
    changes[0, 0, 0] = -1
    fixes = list(gnm_head.pitch_corrections(rest, changes, [[.599], [.601], [.599]], spec))
    assert len(fixes) == 3
    for _, fixed, gap in fixes:
        assert 0 < gap < .2 and grid_pitch_error(fixed, spec) <= .6
        np.testing.assert_array_equal(fixed[-1], rest[-1])
    np.testing.assert_allclose(fixes[0][1], fixes[1][1], atol=.002)
    np.testing.assert_array_equal(fixes[0][1], fixes[2][1])


def test_cheek_grid_requires_matching_dimensions_and_four_valid_anchors():
    spec = FaceGrid("sample", 2, 3, 4., 6.)
    ref = np.eye(3)
    anchor = dict(weights=[.25, .5, .25], indices=[0, 1, 2])
    board = dict(kind="grid", columns=3, contacts=list(range(6)), anchors=[anchor]*4)
    corners = gnm_head.grid_corners(board, spec, ref)
    np.testing.assert_allclose(corners, [anchor["weights"]]*4)
    for invalid in (dict(columns=2), dict(anchors=[]), dict(anchors=[dict(anchor, indices=[-1, 0, 1])]*4),
                    dict(anchors=[dict(anchor, weights=[0, 1, 1])]*4)):
        assert gnm_head.grid_corners({**board, **invalid}, spec, ref) is None


def test_cut_preserves_weight_sum_and_triangle_direction():
    v = np.array([[0., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    x, faces, weights = arm_cut(v, np.array([[0, 1, 2]]), np.eye(3), v[0], v[1])
    np.testing.assert_allclose(weights.sum(1), 1.)
    np.testing.assert_allclose(weights @ v, x)
    assert len(faces) == 2 and x[:, 1].min() == pytest.approx(.085)
    a, b, c = x[faces].transpose(1, 0, 2)
    assert (np.cross(b - a, c - a)[:, 2] < 0).all()


def test_radius_fit_ignores_hidden_torso_even_when_it_is_closer():
    height = np.linspace(.04, .20, 16)
    cloud = np.column_stack((height*0 + .04, height*0, height))
    # Identical axial and angular coordinates but twice the forearm radius.
    torso = cloud * [2, 1, 1]
    bones = np.zeros((32, 4))
    bones[16:, 0] = 1
    old = dict(tracks=["skin/ulna_r", "skin/sacrum"], bone=pack(bones),
               weight=pack(np.tile([1, 0, 0, 0], (32, 1))),
               restPoints=pack(np.vstack((cloud, torso))*1000))
    sample = np.array([[.045, 0, .12], [.045, 0, .26], [.045, 0, 0]])
    adjusted = fit_sleeve_radius(sample, old, np.zeros(3), np.array([0., 0., .26]))
    np.testing.assert_allclose(adjusted[:, 0], [.04, .045, .045], atol=1e-7)
    with pytest.raises(ValueError, match="Insufficient"):
        fit_sleeve_radius(sample, dict(old, tracks=["skin/head", "skin/sacrum"]),
                          np.zeros(3), np.array([0., 0., .26]))


def test_elbow_blend_is_continuous_and_local():
    joints = dict(humerus_r=[0, 0, -.29], ulna_r=[0, 0, 0], lunate_r=[0, 0, .26])
    heights = np.linspace(-.12, .12, 31)
    p = np.column_stack((heights*0, heights*0 + .04, heights))
    weights = np.column_stack((heights < 0, heights >= 0, heights*0))
    weights[0] = [0, 0, 1]
    elbow_weights(p, weights, list(joints), "_r", lambda k: np.asarray(joints[k]))
    np.testing.assert_allclose(weights.sum(1), 1.)
    np.testing.assert_allclose(weights[0], [0, 0, 1])
    assert weights[15, 1] == pytest.approx(.5)
    assert np.max(abs(np.diff(weights[:, 1]))) < .08


def test_knuckle_weights_stay_on_connected_surface_and_leave_tips_alone():
    weights = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                        [1., 0., 0.], [1., 0., 0.], [1., 0., 0.]])
    before = weights.copy()
    blend_knuckles(weights, ["lunate_r", "2proxph_r", "distph2_r"], np.array([[0, 1, 2], [3, 4, 5]]))
    np.testing.assert_allclose(weights.sum(1), 1.)
    np.testing.assert_array_equal(weights[[0, 2, 3, 4, 5]], before[[0, 2, 3, 4, 5]])
    assert weights[1, 0] > 0 and weights[1, 2] > 0


def test_mesh_fit_preserves_global_affine_motion_and_disconnected_surfaces():
    triangle = np.array([[0., 0., 0.], [.01, 0, 0], [0, .01, 0]])
    p = np.vstack((triangle, triangle))
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    matrices = np.tile(np.diag([.8, 1.2, 1.]), (len(p), 1, 1))
    target = p @ matrices[0].T
    target[3:] += .03
    np.testing.assert_allclose(relax_registration(p, target, faces, matrices), target, atol=1e-10)
    disturbed = target.copy()
    disturbed[0, 2] += .01
    fixed = relax_registration(p, disturbed, faces, matrices)
    np.testing.assert_allclose(fixed[3:], target[3:], atol=1e-10)
    assert np.ptp(fixed[:3, 2]) < .001


def test_installed_body_registration():
    root = os.getenv("POSE_STUDIO_HOME")
    if not root or not gnm.asset(root, "body").is_file():
        pytest.skip("Optional GNM Body asset")
    pytest.importorskip("mujoco")
    myo = pytest.importorskip("myo_sim")
    from anatomy_gnm import body
    from anatomy_proportions import display_model
    from anatomy_skin import bone_cloud
    from male_surface import bind_pose

    model = display_model(myo.load("myofullbody")[0])
    rest = bind_pose(model)
    skin = body(root, model, np.asarray)
    np.testing.assert_allclose(skin["weight"].sum(1), 1.)
    assert np.isfinite(skin["restPoints"]).all()
    for part, bodies in [("head", ["head"]), ("calcn_r", ["talus_r", "calcn_r", "toes_r"]),
                         ("calcn_l", ["talus_l", "calcn_l", "toes_l"])]:
        index = skin["tracks"].index("skin/" + part)
        v = skin["restPoints"][((skin["bone"] == index)*skin["weight"]).sum(1) > .5]
        bones = 1000 * bone_cloud(model, rest, [model.geom(i).name for i in np.flatnonzero(model.geom_group == 0)
                                                if model.body(model.geom_bodyid[i]).name in bodies])
        assert (v.min(0) < bones.min(0)).all() and (v.max(0) > bones.max(0)).all()
        np.testing.assert_allclose((v.max(0)+v.min(0))/2, (bones.max(0)+bones.min(0))/2, atol=2.)


def test_projection_interior_edge_and_sleeve_metadata():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2]])
    targets = np.array([[.25, .25, 1], [1., 1., 0.]])
    ids, w, d = project(targets, vertices, faces)
    np.testing.assert_allclose(w, [[.5, .25, .25], [0., .5, .5]])
    np.testing.assert_allclose(d, [1., np.sqrt(.5)])
    sleeve = dict(indices=pack(ids), weights=pack(w), channels=["B", "A"],
                  rms=pack([1., 2.]), valid=pack([1, 0]))
    old = dict(restPoints=pack(vertices + [0, 0, 1]))
    new = rebind(sleeve, old, vertices, faces, pack)
    assert all(new[key] == sleeve[key] for key in ("rms", "valid", "channels"))
    np.testing.assert_allclose(unpack(new["weights"]).reshape(-1, 3), w)
    np.testing.assert_allclose(new["gnmShiftMm"], 1.)
    with pytest.raises(ValueError, match="too far"):
        rebind(sleeve, old, vertices + 40, faces, pack)
    for invalid in (dict(indices=pack([[-1, 0, 1]]*2)), dict(indices=pack([[0, .5, 1]]*2)),
                    dict(weights=pack([[0, .3, .3]]*2))):
        with pytest.raises(ValueError, match="source sleeve"):
            rebind({**sleeve, **invalid}, old, vertices, faces, pack)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node required for viewer checks")
def test_surface_change_keeps_the_recording_and_ignores_stale_loads():
    ui = Path(__file__).resolve().parents[1] / "scripts" / "pose_studio_ui"
    checks = """
const assert = require('node:assert/strict');
const mode = "playback", configuration = {gnm:["full"]}, ready = true, location = {hash:""};
let generation = 0;
const fields = {clip:{value:"full"}, gnmBody:{value:"default"}, skinControls:{hidden:false}};
const get = k => fields[k];
const original = {sleeve:{channels:["B","A"], valid:"mask", rms:"signals", indices:"original"}};
const clip = async () => ({skin:original, times:[0,1]});
const json = async () => ({sleeve:{indices:"rebound", weights:"w", gnmShiftMm:[0,1,2]}});
const AnatomyGeometry = {replaySkin:s=>s}, nameSurface = () => {};
const switches = [], window = {poseRenderer:{switchSkin:skin=>switches.push(skin)}};
const status = message => { throw Error(message); };
(async () => {
  setupGNM();
  const button = fields.gnmBody;
  button.value = "google";
  await button.onchange();
  assert.equal(switches[0].sleeve.indices, "rebound");
  for(const key of ["channels","rms","valid"]) assert.equal(switches[0].sleeve[key],original.sleeve[key]);
  button.value = "default";
  await button.onchange();
  assert.equal(switches[1],original);
  button.value = "google";
  const pending = button.onchange();
  generation++;
  await pending;
  assert.equal(switches.length,2);
  assert.equal(button.disabled,false);
})().catch(e=>{ console.error(e); process.exitCode=1; });
"""
    source = (ui / "gnm.js").read_text(encoding="utf8")
    subprocess.run(["node", "-"], input=(source + "\n" + checks).encode(), check=True)


def test_installed_openxr_preview():
    root = os.getenv("POSE_STUDIO_HOME")
    if not root or not gnm.asset(root, "openxr_head").is_file():
        pytest.skip("Optional GNM OpenXR Head asset")
    payload = gnm_head.head(root, np.asarray)
    assert payload["points"].shape == (17821, 3)
    assert (np.linalg.norm(payload["deltas"], axis=2).max(1) > 0).all()
    with gnm.load(root, "openxr_head") as z:
        groups = dict(zip(z["vertex_group_names"], z["vertex_groups"]))
        assert not (groups["eye_exteriors"][payload["faces"]] > .5).all(1).any()
        assert (groups["pupils"][payload["faces"]] > .5).any()
