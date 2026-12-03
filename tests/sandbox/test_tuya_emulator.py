"""The sandbox Tuya emulator must interoperate with the real ``tinytuya`` client (protocol 3.3)."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from dataclasses import replace

import pytest

from homeswarm.core.devices import load_devices
from homeswarm.runtime.tuya_bridge import TuyaBridge
from homeswarm.sandbox import tuya_proto as tp
from homeswarm.sandbox.tuya_device import EmulatedDevice, sandbox_local_key
from homeswarm.sim.house_gen import ROOT

SPECS = {s.id: s for s in load_devices(ROOT / "configs/home/real_home_v1/devices.yaml")}


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture
def emulated():
    started = []

    def start(dev_id: str, fail_p: float = 0.0):
        spec = SPECS[dev_id]
        port = _free_port()
        dev = EmulatedDevice(spec, sandbox_local_key(spec.backend["device_id"]), None, fail_p=fail_p,
                             latency=(0.0, 0.01))
        loop = asyncio.new_event_loop()

        async def run():
            dev.loop = asyncio.get_running_loop()
            await asyncio.start_server(dev.handle, "127.0.0.1", port)

        loop.run_until_complete(run())
        th = threading.Thread(target=loop.run_forever, daemon=True)
        th.start()
        time.sleep(0.2)
        started.append(loop)
        # point the spec at the local emulator; tinytuya always uses port 6668, so patch it
        return dev, replace(spec, backend={**spec.backend, "ip": "127.0.0.1", "port": port}), port

    yield start
    for loop in started:
        loop.call_soon_threadsafe(loop.stop)


def _bridge(spec, port, monkeypatch):
    keys = {spec.backend["device_id"]: sandbox_local_key(spec.backend["device_id"])}
    return TuyaBridge([spec], keys, timeout_s=1.0)


def test_frame_roundtrip():
    key = b"0123456789abcdef"
    payload = tp.encode_device_payload(key, {"dps": {"1": True}}, True)
    buf = bytearray(tp.pack(tp.Frame(7, tp.CONTROL, payload)))
    (fr,) = tp.unpack_stream(buf)
    assert fr.cmd == tp.CONTROL and tp.decode_client_payload(key, fr.payload) == {"dps": {"1": True}}


def test_tinytuya_controls_emulated_lamp(emulated, monkeypatch):
    dev, spec, port = emulated("lamp_z1_a")
    b = _bridge(spec, port, monkeypatch)
    r = b.apply("lamp_z1_a", {"on": True, "bri_pct": 75, "cct_k": 4000})
    assert r.ok, r.error
    assert dev.dps["20"] is True and dev.dps["21"] == "white"
    st = b.read("lamp_z1_a")
    assert st is not None and st.on and abs(st.level - 0.75) < 0.01
    assert abs(2700 + st.aux * 3300 - 4000) < 10


def test_tinytuya_ir_ac_and_curtain(emulated, monkeypatch):
    dev, spec, port = emulated("ac_z2")
    b = _bridge(spec, port, monkeypatch)
    assert b.apply("ac_z2", {"on": True, "setpoint_c": 24}).ok
    assert "temp=24" in dev.dps["201"]
    dev2, spec2, port2 = emulated("curtain_z1")
    b2 = _bridge(spec2, port2, monkeypatch)
    assert b2.apply("curtain_z1", {"position_pct": 75}).ok  # 75 % closed
    st = b2.read("curtain_z1")
    assert st is not None and abs(st.level - 0.75) < 1e-6


def test_retry_masks_unreliable_device(emulated, monkeypatch):
    dev, spec, port = emulated("lamp_z3", fail_p=1.0)  # drops every control frame
    b = _bridge(spec, port, monkeypatch)
    for _ in range(3):
        assert not b.apply("lamp_z3", {"on": True, "bri_pct": 50, "cct_k": 2700}).ok
    assert b.available["lamp_z3"] is False and b.stats["retries"] >= 6
