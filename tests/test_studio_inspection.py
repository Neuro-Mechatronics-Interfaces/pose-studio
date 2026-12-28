"""Regression checks for the packaged replay and the old sleeve surface format."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node required for browser-module checks")
def test_standalone_gnm_hand_import():
    ui = SCRIPTS / "pose_studio_ui"
    settings = (ui / "settings.js").read_text(encoding="utf8")
    source = (ui / "anatomy.js").read_text(encoding="utf8")
    reader = settings[settings.index("async function readScene"):settings.index("async function importClip")]
    checks = """
const assert = require('node:assert/strict');
const ReplayScene = {decode() {}};
const pack = a => Buffer.from(new Float32Array(a).buffer).toString('base64');
const skin = {profile:'gnm-v4', tracks:['finger'], faces:pack([0,1,2]),
  weight:pack([1,0,0,0,1,0,0,0,1,0,0,0]), bone:pack(new Array(12).fill(0)),
  inverseFrames:pack(new Array(16).fill(0)), restPoints:pack(new Array(9).fill(0))};
function file(tracks){
  return Object.assign(new Blob([JSON.stringify({skin,tracks})]), {name:'hand.json'});
}
(async()=>{
  assert.equal((await readScene(file({finger:true}))).skin.profile,'gnm-v4');
  await assert.rejects(readScene(file({})),/Missing GNM/);
})().catch(error=>{console.error(error);process.exitCode=1});
"""
    subprocess.run(["node"], input=source + "\n" + reader + checks, text=True, check=True)


def test_gap_uses_original_fingertips_and_mask(monkeypatch):
    pytest.importorskip("mujoco")
    pytest.importorskip("myo_sim")
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from anatomy_timeline import inspection_tracks

    points = np.zeros((3, 21, 3))
    points[:, 8, 0] = .055
    points[2, 4] = np.nan
    flags = np.zeros((3, 21), bool)
    flags[0, 1] = flags[1, 8] = True
    result = inspection_tracks(points, flags)
    assert result["gapMm"] == [55, 55, None]
    assert result["estimated"] == [False, True, False]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node required for browser-module checks")
def test_sleeve_scene_validation_and_amplitude():
    ui = SCRIPTS / "pose_studio_ui"
    source = "\n".join((ui / file).read_text(encoding="utf8")
                       for file in ("anatomy.js", "inspection.js", "signals.js"))
    checks = """
const assert = require("node:assert/strict");
const pack = v => Buffer.from(new Float32Array(v).buffer).toString("base64");
const raw = {
  channels:["A-017"], electrodes:["U3"], groups:[0], regions:["Strip A"], scale:[5,17],
  valid:pack([1,0,1,1]), rms:pack([10,0,12,22]), binding:"Nominal",
  indices:pack([0,1,2,0,1,2,0,1,2]), weights:pack([1,0,0,0,1,0,0,0,1]), contactIds:pack([0,0,0])
};
const decode = data => AnatomyGeometry.decodeSleeve(data,3,4);
const s = decode(raw);
assert.equal(AnatomyGeometry.amplitude(s,0,[0,1,0]),10);
assert.equal(AnatomyGeometry.amplitude(s,0,[0,1,.1]),null);
assert.equal(AnatomyGeometry.amplitude(s,0,[1,2,1]),12);
assert.equal(AnatomyGeometry.amplitude(s,0,[2,3,.5]),17);
for (const edit of [{valid:pack([1,2,1,1])},{electrodes:[]},{scale:[8,8]},
                    {cadMm:[[0,NaN]]},{weights:pack(new Array(9).fill(.5))}])
  assert.throws(()=>decode({...raw,...edit}));
const skin = {
  tracks:["skin/neck","skin/ulna_r"], faces:pack([0,1,2,1,2,3]),
  bone:pack([1,0,0,0,1,0,0,0,1,0,0,0,0,0,0,0]), weight:pack([1,0,0,0,1,0,0,0,1,0,0,0,1,0,0,0]),
  local:pack(new Array(48).fill(0)), sleeve:raw
};
const arm = AnatomyGeometry.replaySkin(skin,{"skin/neck":true,"skin/ulna_r":true},4);
for(const weights of [[0,0,0,0], [1.1,-.1,0,0], [NaN,0,0,0], [.5,0,0,0]])
  assert.throws(()=>AnatomyGeometry.decodeSkin({...skin, weight:pack(Array(4).fill(weights).flat())}));
assert.throws(()=>AnatomyGeometry.decodeSkin({...skin,material:pack([1,2]),regions:pack([1,2])}));
assert.deepEqual([...AnatomyGeometry.decodeSkin(arm).faces],[0,1,2]);
assert.equal(arm.sleeve,raw);
assert.throws(()=>AnatomyGeometry.replaySkin(skin,{},4));
assert.throws(()=>StudioInspection.validate({gapMm:[1]},[0,1],raw));
assert.throws(()=>StudioInspection.validate({tracks:[{name:"joint",units:"deg",values:[1,2],prediction:[2]}]},[0,1],raw));
assert.throws(()=>StudioSignals.validateNative({columns:[0]},1));
"""
    subprocess.run(["node", "-"], input=source + checks, encoding="utf8", check=True)
