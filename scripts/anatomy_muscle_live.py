"""Local Muscle Viz feeds. One explicit EMG source, no commands to change acquisition."""
from collections import OrderedDict
from contextlib import closing
import json
import socket
import struct
import threading
import time
import uuid

import numpy as np

STALE = .5
MAGIC = struct.pack("<I", 0x2EF07A08)
DIGITS = ("thumb", "index", "middle", "ring", "little")


def hand_snapshot(stream, port, live):
    """Use Studio's existing receiver and IK solution, never rebind MAVIS."""
    if stream is None:
        return dict(poseStatus="Hand receiver off · connect in Studio settings")
    prefix = f"Hand UDP {port}"
    with live.lock:
        stream.pose()
        latest = stream.applied
        if latest is None or time.monotonic() - latest[0] > STALE:
            return dict(poseStatus=prefix+" · waiting")
        points = latest[1][3].get("r")
        if points is None or not np.isfinite(points[[0, 5, 9, 17]]).all():
            return dict(poseStatus=prefix+" · right palm missing")
        fit = stream.fit
        status = next((s for s in fit.status.split(" · ") if s.startswith("R ")), "")
        if "/5 digits" not in status or " 0/5 digits" in status:
            return dict(poseStatus=prefix+" · right hand held")
        rig = fit.hands["r"]
        angles = np.degrees(fit.target[fit.model.jnt_qposadr[rig.digits]])
        roll, dev, flex = np.degrees(fit.target[fit.model.jnt_qposadr[rig.wrist]])
        # Atlas inputs use positive flexion and negative pronation. MyoSim's
        # thumb MP and IP hinges have the opposite flexion sign.
        pose = {"hand_r/flexion": flex, "hand_r/deviation": dev,
                "radius_r/supination": -roll, "thumb_01_r/abduction": angles[0, 1]}
        bends = {}
        for i, digit in enumerate(DIGITS):
            for j, a in enumerate(angles[i, [0, 2, 3]]):
                pose[f"{digit}_0{j+1}_r/flexion"] = -a if not i and j else a
            for j, joint in enumerate(("PIP", "DIP") if i else ("MCP", "IP")):
                start = 1+4*i+j
                u, v = np.diff(points[start:start+3], axis=0)
                size = np.linalg.norm(u)*np.linalg.norm(v)
                if np.isfinite(size) and size > 1e-10:
                    bends[digit.title()+" "+joint] = float(np.degrees(np.arccos(np.clip(u@v/size, -1, 1))))
        return dict(poseStatus=prefix+" · "+status.split(", ")[-1],
                    pose={k: round(float(v), 2) for k, v in pose.items()},
                    bends=bends, poseAge=round(1000*(time.monotonic()-latest[0])),
                    revision=stream.revision)


def binding(labels, channels):
    used = [label for label in labels if label != "-"]
    if not used or len(set(used)) != len(used) or not set(used).issubset(channels):
        raise ValueError("Supply unique sleeve labels in wire order. Use - to skip an input.")
    return {i: channels.index(label) for i, label in enumerate(labels) if label != "-"}


def options(raw, channels):
    kind = raw.get("kind")
    if kind not in ("udp", "lsl", "rhx", "oe"):
        raise ValueError("Choose an EMG source")
    port = raw.get("port")
    if kind != "lsl" and (type(port) is not int or not 1024 <= port < 65535):
        raise ValueError("Invalid local port")
    name = str(raw.get("name", "")).strip()
    if kind in ("lsl", "oe") and not 0 < len(name) <= 128:
        raise ValueError("Provide the exact stream name")
    labels = tuple(str(raw.get("labels", "")).replace(",", " ").split())
    if len(labels) > 1024:
        raise ValueError("Limit the input to 1024 columns")
    if kind in ("oe", "rhx") or labels:
        binding(labels, channels)
    hz = raw.get("hz")
    if kind == "rhx" and (type(hz) not in (float, int) or not 500 <= hz <= 50000):
        raise ValueError("Enter the RHX sample rate in Hz")
    return kind, port, name, labels, hz


class Envelope:
    """Trailing 100 ms demeaned RMS, never bridge missing raw samples."""
    def __init__(self, hz, indices, count):
        if not 100 <= hz <= 50000:
            raise ValueError("Expected raw EMG at 100–50000 Hz")
        self.n = round(hz*.1)
        self.src, self.dst = list(indices), list(indices.values())
        self.count = count
        self.buf = np.empty((0, len(self.src)))
        self.last = -1.
        self.arrival = None

    def push(self, chunk, reset=False):
        x = np.asarray(chunk, dtype=float)[:, self.src]
        now = time.monotonic()
        if reset or (self.arrival is not None and now-self.arrival > STALE):
            self.buf = self.buf[:0]
        self.arrival = now
        self.buf = np.concatenate([self.buf, x])[-self.n:]
        if len(self.buf) < self.n or time.monotonic()-self.last < .016:
            return None
        self.last = time.monotonic()
        out = np.full(self.count, np.nan)
        good = np.isfinite(self.buf).all(axis=0)
        out[np.asarray(self.dst)[good]] = self.buf[:, good].std(axis=0)
        return out


def unpack_rms(raw, channels):
    packet = json.loads(raw)
    if not isinstance(packet, dict) or packet.get("schema") != "emg.rms.v1":
        raise ValueError("Expected emg.rms.v1")
    seq, values = packet["seq"], packet["rms_uv"]
    if type(seq) is not int or seq < 0 or not isinstance(values, dict) or not values:
        raise ValueError("Expected seq and named rms_uv")
    if not values.keys() <= set(channels):
        raise ValueError("Unrecognized sleeve channels")
    out = []
    for label in channels:
        v = values.get(label)
        if v is not None and (type(v) not in (float, int) or not 0 <= v < 1e9):
            raise ValueError("Invalid RMS")
        out.append(np.nan if v is None else v)
    return seq, np.asarray(out)


class Feed:
    """Latest frame only. Replacing a feed cannot publish into its successor."""
    def __init__(self, channels, config):
        self.channels = channels
        self.kind, self.port, self.name, self.labels, self.hz = config
        self.stop = threading.Event()
        self.latest = None
        self.status = "Connecting"
        self.last_poll = time.monotonic()
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def active(self):
        return not self.stop.is_set() and time.monotonic()-self.last_poll < 3

    def publish(self, rms):
        if rms is None:
            return
        self.latest = time.monotonic(), [round(float(v), 2) if np.isfinite(v) else None for v in rms]
        self.status = "Receiving"

    def snapshot(self):
        self.last_poll = time.monotonic()
        current = self.latest
        label = self.kind.upper()+" "+str(self.name or self.port)
        if current and self.last_poll-current[0] <= STALE:
            return dict(emgStatus=label, rms=current[1], emgAge=max(0,round((self.last_poll-current[0])*1000)))
        status = "Signal paused" if self.status == "Receiving" else self.status
        return dict(emgStatus=label+" · "+status)

    def run(self):
        while self.active():
            try:
                getattr(self, self.kind)()
            except (OSError, ValueError, ImportError, RuntimeError, TypeError, KeyError, OverflowError) as exc:
                self.status = str(exc)[:135]
            except Exception as exc:  # Optional LSL and ZMQ library exceptions
                self.status = type(exc).__name__+": "+str(exc)[:110]
            self.latest = None
            self.stop.wait(1)

    def udp(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("127.0.0.1", self.port))
            sock.settimeout(.12)
            self.status = "Waiting for labeled RMS"
            last, at = -1, 0
            while self.active():
                try:
                    seq, rms = unpack_rms(sock.recv(65535), self.channels)
                except TimeoutError:
                    continue
                except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                    self.status = "Invalid packet · expected emg.rms.v1"
                    continue
                if seq <= last and time.monotonic()-at < 1:
                    continue
                last, at = seq, time.monotonic()
                self.publish(rms)

    def rhx(self):
        # Passive RHD wide-band waveform reader. The wire has no channel names.
        env = Envelope(self.hz, binding(self.labels, self.channels), len(self.channels))
        dtype = np.dtype([("tick","<u4"),("x","<u2",(len(self.labels),))])
        size = 4+128*dtype.itemsize
        buf, expected = bytearray(), None
        with socket.create_connection(("127.0.0.1", self.port), .6) as sock:
            sock.settimeout(.15)
            self.status = "Waiting for RHD wideband"
            while self.active():
                try:
                    block = sock.recv(262144)
                except TimeoutError:
                    continue
                if not block:
                    raise OSError("RHX disconnected")
                buf.extend(block)
                while len(buf) >= size+4:
                    if buf[:4] != MAGIC or buf[size:size+4] != MAGIC:
                        raise ValueError("RHX layout mismatch · check wideband columns")
                    rows = np.frombuffer(bytes(buf[4:size]), dtype=dtype)
                    del buf[:size]
                    ticks = rows["tick"]
                    if not (np.diff(ticks) == 1).all():
                        raise ValueError("Invalid RHX timestamps")
                    reset = expected is not None and int(ticks[0]) != expected
                    expected = (int(ticks[-1])+1) % (1<<32)
                    if reset:
                        self.latest = None
                    self.publish(env.push((rows["x"].astype(float)-32768)*.195, reset))

    def lsl(self):
        import pylsl as lsl
        self.status = "Looking for outlet"
        matches = lsl.resolve_byprop("name", self.name, timeout=.75)
        if len(matches) != 1:
            raise ValueError("No unique LSL outlet with this name")
        inlet = lsl.StreamInlet(matches[0], max_buflen=1, recover=False)
        try:
            info = inlet.info(timeout=1)
            n, hz = info.channel_count(), info.nominal_srate()
            if not 1 <= n <= 1024:
                raise ValueError("Invalid LSL channel count")
            labels = list(self.labels)
            if not labels:
                node = info.desc().child("channels").child("channel")
                for _ in range(n):
                    unit = node.child_value("unit").lower().replace("μ","u").replace("µ","u")
                    if unit not in ("uv","microvolts","microvolt"):
                        raise ValueError("Provide a wire map and confirm µV input")
                    labels.append(node.child_value("label"))
                    node = node.next_sibling("channel")
            if len(labels) != n:
                raise ValueError("Map length differs from LSL channel count")
            env = Envelope(hz, binding(labels, self.channels), len(self.channels))
            previous = None
            self.status = "Waiting for raw samples"
            while self.active():
                values, stamps = inlet.pull_chunk(timeout=.02, max_samples=max(1,int(hz*.025)))
                if not stamps:
                    continue
                intervals = np.diff(stamps)
                gaps = np.flatnonzero((intervals > 2.5/hz) | (intervals <= 0))
                reset = bool(len(gaps)) or (previous is not None and not 0 < stamps[0]-previous <= 2.5/hz)
                if reset:
                    self.latest = None
                previous = stamps[-1]
                self.publish(env.push(values[int(gaps[-1])+1:] if len(gaps) else values, reset))
        finally:
            inlet.close_stream()

    def oe(self):
        import zmq
        context = zmq.Context.instance()
        indices = binding(self.labels, self.channels)
        pending = OrderedDict()
        beat, client = 0, str(uuid.uuid4())
        env = hz = expected = None
        with closing(context.socket(zmq.SUB)) as sub:
            sub.linger = 0
            sub.setsockopt(zmq.SUBSCRIBE, b"DATA")
            sub.connect(f"tcp://127.0.0.1:{self.port}")
            self.status = "Waiting for mapped channels"
            while self.active():
                if time.monotonic() >= beat:
                    with closing(context.socket(zmq.REQ)) as req:
                        req.linger = 100
                        req.connect(f"tcp://127.0.0.1:{self.port+1}")
                        req.send_json(dict(application="Pose Studio", uuid=client, type="heartbeat"))
                    beat = time.monotonic()+2
                if not sub.poll(80):
                    continue
                parts = sub.recv_multipart()
                if len(parts) != 3 or parts[0].rstrip(b"\x00") != b"DATA":
                    continue
                head = json.loads(parts[1])
                meta = {**head, **head["content"]}
                if meta.get("stream") != self.name:
                    continue
                k, start = int(meta["channel_num"]), int(meta["sample_num"])
                if k not in indices or (expected is not None and start < expected):
                    continue
                samples = np.frombuffer(parts[2], dtype="<f4")
                if not 0 < samples.size == int(meta["num_samples"]) <= 65536:
                    raise ValueError("Invalid sample count")
                if hz != float(meta["sample_rate"]):
                    hz = float(meta["sample_rate"])
                    env = Envelope(hz, binding([self.labels[j] for j in indices], self.channels), len(self.channels))
                    pending.clear()
                    self.latest = expected = None
                group = pending.setdefault(start,{})
                group[k] = samples
                if len(pending)>8:
                    pending.popitem(last=False)
                    self.status = "Incomplete channel set"
                if len(group) == len(indices):
                    pending.pop(start, None)
                    reset = expected is not None and expected != start
                    expected = start+samples.size
                    if reset:
                        self.latest = None
                    self.publish(env.push(np.column_stack([group[j] for j in indices]), reset))
