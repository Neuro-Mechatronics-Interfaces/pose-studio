"""Checks for optional optical fitting and display-only soft tissue."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_length_uses_observed_wrist_and_rejects_outliers(monkeypatch):
    pytest.importorskip("mujoco")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from anatomy_calibration import estimate_length
    body = np.zeros((100, 33, 3))
    hand = np.zeros((100, 21, 3))
    estimated = np.zeros((100, 21), bool)
    body[:, 14, 0] = .28
    body[0, 14, 0] = .8
    body[1, 14] = np.nan
    body[2, 16, 1] = .15
    estimated[60:, 0] = True
    body[60:, 14, 0] = .22
    fit = estimate_length(body, hand, estimated)
    assert fit["lengthMm"] == pytest.approx(280)
    assert (fit["samples"], fit["observed"]) == (57, 58)
    estimated[:40] = True
    with pytest.raises(ValueError, match="30 observed"):
        estimate_length(body, hand, estimated)


def test_arm_calibration_changes_only_display_copy(monkeypatch):
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("myo_sim")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from anatomy_calibration import calibrated_arm
    from anatomy_sleeve import forearm_frame
    from live_myohand import Tracking

    source = Tracking(None, "myoarm").model
    length = forearm_frame(source)[2]
    vertices = source.mesh_vert.copy()
    positions = source.body_pos.copy()
    model, fit = calibrated_arm(source, {"lengthMm": length * 1.08})
    np.testing.assert_array_equal(source.mesh_vert, vertices)
    np.testing.assert_array_equal(source.body_pos, positions)
    assert fit["fittedMm"] == pytest.approx(length * 1.08, abs=.1)
    np.testing.assert_array_equal(model.body("midph3_r").pos, source.body("midph3_r").pos)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    assert np.isfinite(data.ten_length).all()
    with pytest.raises(ValueError, match="20%"):
        calibrated_arm(source, {"lengthMm": length * 2})


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for skin motion tests")
def test_contact_and_muscle_motion():
    ui = SCRIPTS / "pose_studio_ui"
    js = "\n".join((ui / name).read_text(encoding="utf8") for name in ("anatomy.js", "tissue.js"))
    checks = """
const assert = require('node:assert/strict');
assert.equal(StudioTissue.bind({profile:'other'}),null);
const identity = (x,y,z) => [1,0,0,0,0,1,0,0,0,0,1,0,x,y,z,1];
const tracks=[], inverse=[],rest=[],bone=[],weight=[],faces=[];
// Two overlapping cylinders and three well separated ones.
for (let d=1; d<=5; d++) {
  const x=[0,-60,0,14,50,80][d];
  const names=d===1?['firstmc','proximal_thumb','distal_thumb']:[d+'proxph','midph'+d,'distph'+d];
  const joint=tracks.length;
  names.forEach((name,j)=>{tracks.push('skin/'+name+'_r');inverse.push(...identity(-x,0,-30*j));});
  for (let j=0; j<5; j++) for (let i=0;i<16;i++) {
    const v=rest.length/3;
    rest.push(x+8*Math.cos(i*Math.PI/8),8*Math.sin(i*Math.PI/8),30+10*j);
    bone.push(joint,0,0,0);weight.push(1,0,0,0);
    if (j) {
      const u=i===15?v-15:v+1;
      faces.push(v-16,u-16,v,v,u-16,u);
    }
  }
}
const positions=Float32Array.from(rest), skin={profile:"gnm-v4",tracks,inverse:new Float32Array(inverse),
  weight,bone,allFaces:faces,rest,positions};
const work=StudioTissue.bind(skin);
work.apply();
assert(positions[3*112]<7 && positions[3*200]>7);
const first=positions.slice();positions.set(rest);work.apply();assert.deepEqual(positions,first);
assert(StudioTissue.armPath('FDS2_tendon') && !StudioTissue.armPath('DELT1_tendon'));
const arm={...skin,tracks:['skin/ulna_r'],weight:[1,0,0,0],bone:[0,0,0,0],
  rest:[30,0,125],positions:[30,0,125],allFaces:[]};
const sleeve={channels:['A'],groups:[0],contacts:[0],indices:[0,0,0],weights:[1,0,0],
  scale:[0,100],valid:[1,0],rms:[100,100]};
const fixture=StudioTissue.bind(arm,sleeve);
fixture.poses=new Map([['skin/ulna_r',identity(0,0,0)],['skin/lunate_r',identity(0,0,250)]]);
fixture.rings=[[24,0,125,7,.3]];
const lift=(rms,mix)=>{arm.positions=[...arm.rest]; fixture.rms=rms;fixture.frame=[0,1,mix];
  fixture.apply();return arm.positions[0]-30;};
assert(lift(false,0)>0 && lift(true,0)>lift(false,0) && lift(true,0)<=3);
assert.equal(lift(true,.5),lift(false,0));
assert.equal(lift(true,1),lift(false,0));
assert.deepEqual(sleeve.rms,[100,100]);
"""
    subprocess.run(["node", "-"], input=js + checks, encoding="utf8", check=True)
