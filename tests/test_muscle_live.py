"""No hardware, recordings or participant inputs required."""
import json
from pathlib import Path
import socket
import threading
import time

import numpy as np
import pytest


@pytest.fixture
def ml(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import anatomy_muscle_live
    return anatomy_muscle_live


def test_mapping_and_gap(ml):
    labels = ["B","A","C"]
    mapping = ml.binding(["A","-","B"], labels)
    env = ml.Envelope(1000, mapping, 3)
    x = np.tile([[103, 500, 1], [97, 500, -1]], (50,1))
    np.testing.assert_allclose(env.push(x), [1,3,np.nan])
    assert env.push(x[:30], reset=True) is None
    for bad in (["-"], ["X"], ["A","A"]):
        with pytest.raises(ValueError):
            ml.binding(bad, labels)
    for bad in ({"A":-1}, {"A":True}, {"X":9}, {}):
        with pytest.raises(ValueError):
            ml.unpack_rms(json.dumps(dict(schema="emg.rms.v1",seq=0,rms_uv=bad)), labels)
    _, values = ml.unpack_rms(json.dumps(dict(schema="emg.rms.v1",seq=1,rms_uv={"A":0,"C":None})), labels)
    np.testing.assert_allclose(values,[np.nan,0,np.nan])


def test_stale_fails_dark(ml):
    feed = object.__new__(ml.Feed)
    feed.kind, feed.name, feed.port = "udp","",50124
    feed.publish(np.array([1.,np.nan]))
    assert feed.snapshot()["rms"] == [1.,None]
    feed.latest = (time.monotonic()-1, feed.latest[1])
    assert "rms" not in feed.snapshot()


def test_hand_angles(ml):
    pytest.importorskip("mujoco")
    pytest.importorskip("myo_sim")
    from pose_stream import BodyStream
    from pose_studio import LiveUpperBody
    live = LiveUpperBody(dict(parts=[],paths=[]))
    stream = BodyStream(0, live.model)
    try:
        hand = stream.fit.hands["r"]
        hand.data.qpos[:] = stream.fit.target
        hand.data.qpos[live.model.jnt_qposadr[hand.digits[1,2]]] = .96
        points = hand.forward().copy()
        stream.latest = time.monotonic(), (3.,None,np.full((33,3),np.nan),{"r":points})
        packet = ml.hand_snapshot(stream,5011,live)
        assert packet["bends"]["Index PIP"] > 30
        assert packet["pose"]["index_02_r/flexion"] > 30
        stream.latest = time.monotonic(), (4.,None,np.full((33,3),np.nan),{"l":points})
        assert "pose" not in ml.hand_snapshot(stream,5011,live)
    finally:
        stream.sock.close()
