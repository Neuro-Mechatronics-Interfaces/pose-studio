"""Offline checks. No third-party geometry or recorded signals required."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
UI = SCRIPTS / "pose_studio_ui"


def test_muscle_panel_assets():
    """The panel and all local assets must exist even without an installed atlas."""
    import re

    html = (UI / "muscle.html").read_text(encoding="utf-8")
    assets = set(re.findall(r'(?:href|src)="/muscle/([^"]+)"', html))
    assert {"muscle.js", "muscle.css", "three.js"} <= assets
    for asset in assets - {"three.js"}:
        assert (UI / asset).is_file(), asset
    assert (UI / "studio_muscle.js").is_file()


def test_unobserved_angles_are_missing(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from anatomy_muscle_build import dec
    from anatomy_muscle_replay import observed_bends
    h = np.zeros((4,21,3))
    h[:,6,0] = 1
    h[:,7,:2] = [1,1]
    h[:,8,:2] = [1,2]
    h[2,7] = np.nan
    h[3,7] = h[3,6]
    imputed = np.zeros((4,21),bool)
    imputed[1,5] = True
    result = observed_bends(h, imputed)
    assert len(result) == 10
    np.testing.assert_allclose(dec(result["Index PIP"],1).ravel(),[90,np.nan,np.nan,np.nan])
    np.testing.assert_allclose(dec(result["Index DIP"],1).ravel(),[0,0,np.nan,np.nan])


def test_no_automatic_replay(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setenv("POSE_STUDIO_HOME",str(tmp_path))
    from anatomy_muscle_viz import pages
    assert pages(UI) == ({}, False)
    with pytest.raises(ValueError, match="reference"):
        pages(UI, tmp_path/"unknown.gz")
    d = tmp_path/"MuscleViz"
    d.mkdir()
    (d/"three.min.js").write_bytes(b"untrusted")
    (d/"atlas.json.gz").write_bytes(b"unknown")
    assert pages(UI) == ({}, False)
    with pytest.raises(ValueError, match="Three.js"):
        pages(UI, tmp_path/"unknown.gz")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node required to test heat interpolation")
def test_no_cross_strip_bleed_and_missing_samples():
    source=(UI/"muscle_heat.js").read_text(encoding="utf8")
    metrics=(UI/"muscle.js").read_text(encoding="utf8").split("function traces(")[0]
    code="""
const assert=require("node:assert/strict");
const field=VizHeat.kernel([0,0,1,1],[[0,0],[10,0],[0,20],[10,20]],
  [[2,1],[12,1],[2,4],[12,4]],16,6,()=>[1,1],false);
const data=new Uint8Array(16*6*4);
function rgb(x,y) {const k=(16*y+x)*4;return [...data.slice(k,k+3)]}
field(data,[10,10,90,90],10,90,-1,false);
assert.deepEqual(rgb(5,1),VizHeat.shade(10,10,90));
assert.deepEqual(rgb(5,4),VizHeat.shade(90,10,90));
field(data,[NaN,10,90,90],10,90,-1,false);
assert.deepEqual(rgb(2,1),VizHeat.shade(NaN,10,90));
const x=Array.from({length:100},(_,i)=>i);
assert.equal(overlap(x,x).hits.length,25);
assert.equal(overlap(x,x.map(()=>0)),null);
assert.equal(overlap(x,x.map(v=>v<30?v:NaN)).n,30);
assert.equal(overlap(x,x.map(v=>v<29?v:NaN)),null);
"""
    subprocess.run(["node","-"],input=source+"\n"+metrics+"\n"+code,encoding="utf8",check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node required for muscle RMS checks")
def test_belly_support_and_digit_filter():
    source = (UI / "muscle_scene.js").read_text(encoding="utf8").split("function createAtlas(")[0]
    filters = (UI / "muscle.js").read_text(encoding="utf8").split("function traces(")[0]
    code = """
const assert = require("node:assert/strict");
const contact = x => ({pos:{x,y:0,z:0},normal:{x:0,y:0,z:1}});
const pads = [-3,3,35,45].map(contact);
const belly = [{x:0,y:0,z:-5}];
const result = localActivity(belly,pads,[30,40,900,800]);
assert.equal(result.support.length,2);
assert.ok(Math.abs(result.uv-Math.sqrt(1250))<1e-8);
assert.equal(result.channel,1);
assert.equal(localActivity(belly,pads,[30,NaN,900,800]),null);
assert.equal(localActivity(belly,pads,[NaN,NaN,NaN,NaN]),null);
assert.equal(localActivity(belly,pads,[0,0,900,800]).uv,0);
for(const z of [1,-28])assert.equal(localActivity([{x:0,y:0,z}],pads,[10,20,30,40]),null);
assert.equal(forearmBelly({layer:"muscles",group:"thenar_muscles_r"}),false);
assert.equal(forearmBelly({layer:"muscles",group:"hypothenar_muscles_r"}),false);
assert.equal(forearmBelly({layer:"bones",group:"radius_r"}),false);
assert.equal(forearmBelly({layer:"muscles",group:"extensor_digitorum_r"}),true);
assert.ok(digitCandidate("right extensor indicis","Index PIP"));
assert.ok(!digitCandidate("right extensor indicis","Little PIP"));
assert.ok(digitCandidate("right flexor digitorum profundus","Little DIP"));
assert.ok(!digitCandidate("right flexor digitorum profundus","Thumb IP"));
"""
    subprocess.run(["node", "-"], input=source+"\n"+filters+"\n"+code, encoding="utf8", check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node required for hand projections")
def test_hand_projection_routes_and_gaps():
    source = (UI / "muscle_routes.js").read_text(encoding="utf8")
    code = """
const assert = require("node:assert/strict");
const parts = ["FMA38638","FMA38640","FMA38525","FMA38504","FMA38482","FMA38460"]
    .map(id=>({id,layer:"muscles"}));
const scores = [.2,.5,.75,.25,.4,.95].map((level,index)=>({index,level}));
const all = HandRoutes.project(parts,scores);
assert.deepEqual(all.hand.slice(1).map(h=>h.source.index),[4,2,1,1,1]);
assert.deepEqual([...all.paths.get("FMA38638")],[.5,0,.5,.5,.5,.5]);
assert.ok(!all.paths.has("FMA38460"));
assert.equal(HandRoutes.project(parts,[]).hand.some(Boolean),false);
assert.equal(HandRoutes.project(parts,[{index:0,level:0}]).paths.size,0);
assert.deepEqual(HandRoutes.destinations({layer:"bones",id:"FMA38525"}),[]);
const index = HandRoutes.project(parts,scores,2);
assert.deepEqual([...index.paths.get("FMA38638")],[.5,0,.5,0,0,0]);
assert.equal(index.paths.has("FMA38504"),false);
assert.equal(index.hand.filter(Boolean).length,1);
assert.equal(HandRoutes.motion([0,12],[0,.1],1),1);
assert.equal(HandRoutes.motion([NaN,12],[0,.1],1),null);
assert.equal(HandRoutes.motion([0,12],[0,1],1),null);
const still=HandRoutes.project(parts,scores,2,[null,null,0]);
assert.ok(still.hand[2].level<index.hand[2].level);
assert.equal(scores[2].level,.75);
const pos=[],tri=[];
for(const x of [20,-25,0,-10]){
  const k=pos.length/3;
  for(let i=0;i<101;i++)pos.push(x,-60-i/10,i%2);
  for(let i=2;i<101;i++)tri.push(k,k+i-1,k+i);
}
const route=HandRoutes.labels(parts[0],pos,tri);
assert.deepEqual([0,101,202,303].map(i=>route[i]),[5,2,4,3]);
assert.equal(HandRoutes.labels(parts[0],pos,[]),null);
const palm=HandRoutes.labels({layer:"muscles",id:"FMA42404"},pos,tri);
assert.deepEqual([0,101,202,303].map(i=>palm[i]),[4,2,3,3]);
const attr={array:new Float32Array(route.length)};
const structure={...parts[0],route,mesh:{geometry:{attributes:{routeLevel:attr}}}};
HandRoutes.paint([structure],index);
assert.equal(attr.array[101],.5);
assert.equal(attr.array[202],0);
HandRoutes.paint([structure],HandRoutes.project(parts,[]));
assert.ok(!attr.array.some(Boolean));
"""
    subprocess.run(["node", "-"], input=source+"\n"+code, encoding="utf8", check=True)
