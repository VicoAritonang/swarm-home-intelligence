"""Emulated Tuya WiFi device (lamp / plug / curtain / IR blaster) speaking LAN protocol 3.3.

One container per device (own IP on the sandbox network), so the runtime's ``tuya_bridge``
talks to it with the real ``tinytuya`` client exactly as it would to hardware. Physical
effects go to the HIL world over an MQTT *back-channel* (``sandbox/dev/<id>/...``) that the
HomeSwarm runtime never reads:

* ``sandbox/dev/<id>/state``    device → world: DP state after a LAN command
* ``sandbox/dev/<id>/physical`` world → device: wall switch / remote used by an occupant,
                                power-meter readings (DP 19)

Fault model (docs/12 §5): latency U[0.1, 0.8] s, 2 % dropped commands, optional offline
windows triggered by ``sandbox/dev/<id>/fault``.

Run: ``python -m homeswarm.sandbox.tuya_device --device lamp_z1_a``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import socket
import time
from pathlib import Path
from typing import Any

from homeswarm.core.devices import DeviceSpec, load_devices
from homeswarm.sandbox import tuya_proto as tp

log = logging.getLogger("tuya-dev")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEVICES = ROOT / "configs" / "home" / "real_home_v1" / "devices.yaml"


def sandbox_local_key(dev_id: str) -> str:
    """Deterministic 16-char key for the sandbox only (real keys come from `tinytuya wizard`)."""
    import hashlib

    return hashlib.sha256(f"homeswarm-sandbox:{dev_id}".encode()).hexdigest()[:16]


def initial_dps(spec: DeviceSpec) -> dict[str, Any]:
    dp = spec.backend.get("dp_map", {})
    if spec.cls == "lamp":
        return {dp.get("on", "20"): False, dp.get("mode", "21"): "white", dp.get("bri", "22"): 500,
                dp.get("cct", "23"): 400}
    if spec.cls in ("plug", "fan"):
        return {dp.get("on", "1"): spec.cls == "plug", "18": 0, dp.get("power", "19"): 0, "20": 2200}
    if spec.cls == "curtain":
        return {dp.get("control", "1"): "stop", dp.get("position", "2"): 100, dp.get("position_state", "3"): 100}
    if spec.cls == "ac":  # IR blaster: no readable AC state
        return {dp.get("ir_send", "201"): ""}
    return {}


class EmulatedDevice:
    def __init__(self, spec: DeviceSpec, local_key: str, mqtt_host: str | None, fail_p: float = 0.02,
                 latency: tuple[float, float] = (0.1, 0.8)):
        self.spec = spec
        self.dev_id = spec.backend.get("device_id", spec.id)
        self.key = local_key.encode()
        self.dps = initial_dps(spec)
        self.fail_p = fail_p
        self.latency = latency
        self.offline_until = 0.0
        self.writers: set[asyncio.StreamWriter] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.stats = {"control": 0, "query": 0, "dropped": 0, "pushed": 0}
        self.mqtt = None
        self.mqtt_host = mqtt_host

    # ------------------------------------------------------------- back-channel
    def start_mqtt(self) -> None:
        if not self.mqtt_host:
            return
        import paho.mqtt.client as mqtt

        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dev-{self.spec.id}")
        c.on_connect = lambda cl, *_: cl.subscribe([(f"sandbox/dev/{self.spec.id}/physical", 1),
                                                    (f"sandbox/dev/{self.spec.id}/fault", 1)])
        c.on_message = self._on_mqtt
        c.connect_async(self.mqtt_host, 1883)
        c.loop_start()
        self.mqtt = c

    def _on_mqtt(self, _c, _u, msg) -> None:
        body = json.loads(msg.payload)
        if msg.topic.endswith("/fault"):
            self.offline_until = time.time() + float(body.get("offline_s", 0))
            return
        changed = {k: v for k, v in body.get("dps", {}).items() if self.dps.get(k) != v}
        self.dps.update(body.get("dps", {}))
        if changed and self.loop and body.get("source") == "user":
            asyncio.run_coroutine_threadsafe(self._push(changed), self.loop)
        elif changed and self.loop and body.get("source") == "meter":
            asyncio.run_coroutine_threadsafe(self._push(changed), self.loop)

    def _report(self, source: str = "lan") -> None:
        if self.mqtt is not None:
            self.mqtt.publish(f"sandbox/dev/{self.spec.id}/state",
                              json.dumps({"id": self.spec.id, "dps": self.dps, "source": source, "ts": time.time()}),
                              qos=1)

    async def _push(self, changed: dict[str, Any]) -> None:
        """Unsolicited STATUS (cmd 8) to connected persistent sockets, like real devices do."""
        payload = tp.encode_device_payload(self.key, {"devId": self.dev_id, "dps": changed, "t": int(time.time())},
                                           with_header=True)
        frame = tp.pack(tp.Frame(0, tp.STATUS, payload, retcode=0))
        for w in list(self.writers):
            try:
                w.write(frame)
                await w.drain()
                self.stats["pushed"] += 1
            except (ConnectionError, OSError):
                self.writers.discard(w)

    # ------------------------------------------------------------- LAN protocol
    def _apply(self, dps: dict[str, Any]) -> dict[str, Any]:
        dp = self.spec.backend.get("dp_map", {})
        changed: dict[str, Any] = {}
        for k, v in dps.items():
            k = str(k)
            if self.spec.cls == "curtain" and k == dp.get("control", "1"):
                target = {"open": 100, "close": 0}.get(v)
                if target is not None:
                    changed[dp.get("position", "2")] = target
                    changed[dp.get("position_state", "3")] = target
                changed[k] = v
            elif self.spec.cls == "curtain" and k == dp.get("position", "2"):
                changed[k] = int(v)
                changed[dp.get("position_state", "3")] = int(v)  # motor travel ≈ seconds ≪ 1 sim minute
            else:
                changed[k] = v
        self.dps.update(changed)
        return changed

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writers.add(writer)
        buf = bytearray()
        try:
            while True:
                data = await reader.read(4096)
                if not data:
                    break
                buf.extend(data)
                for fr in tp.unpack_stream(buf):
                    await self._handle_frame(fr, writer)
        except (ConnectionError, OSError, ValueError) as e:
            log.debug("conn closed: %s", e)
        finally:
            self.writers.discard(writer)
            writer.close()

    async def _handle_frame(self, fr: tp.Frame, writer: asyncio.StreamWriter) -> None:
        if time.time() < self.offline_until:
            return  # device offline: silently ignore
        if fr.cmd in (tp.CONTROL, tp.CONTROL_NEW) and random.random() < self.fail_p:
            self.stats["dropped"] += 1
            return
        await asyncio.sleep(random.uniform(*self.latency))
        try:
            req = tp.decode_client_payload(self.key, fr.payload)
        except Exception as e:  # noqa: BLE001 - wrong key / garbage: real devices just drop it
            log.warning("bad payload from client: %s", e)
            return
        if fr.cmd == tp.HEART_BEAT:
            writer.write(tp.pack(tp.Frame(fr.seq, tp.HEART_BEAT, b"", retcode=0)))
        elif fr.cmd in (tp.DP_QUERY, tp.DP_QUERY_NEW):
            self.stats["query"] += 1
            body = {"devId": self.dev_id, "dps": self.dps, "t": int(time.time())}
            writer.write(tp.pack(tp.Frame(fr.seq, fr.cmd, tp.encode_device_payload(self.key, body, False), retcode=0)))
        elif fr.cmd in (tp.CONTROL, tp.CONTROL_NEW):
            self.stats["control"] += 1
            changed = self._apply(req.get("dps", {}))
            writer.write(tp.pack(tp.Frame(fr.seq, fr.cmd, b"", retcode=0)))
            body = {"devId": self.dev_id, "dps": changed, "t": int(time.time())}
            writer.write(tp.pack(tp.Frame(fr.seq, tp.STATUS, tp.encode_device_payload(self.key, body, True), retcode=0)))
            self._report("lan")
        elif fr.cmd == tp.UPDATEDPS:
            body = {"devId": self.dev_id, "dps": self.dps, "t": int(time.time())}
            writer.write(tp.pack(tp.Frame(fr.seq, tp.STATUS, tp.encode_device_payload(self.key, body, True), retcode=0)))
        await writer.drain()

    async def broadcast(self, ip: str) -> None:
        """UDP discovery on 6667 so `python -m tinytuya scan` finds the emulated device."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        pkt = tp.discovery_packet(self.dev_id, ip)
        while True:
            try:
                sock.sendto(pkt, ("255.255.255.255", 6667))
            except OSError:
                pass
            await asyncio.sleep(5)

    async def serve(self, host: str = "0.0.0.0", port: int = 6668) -> None:
        self.loop = asyncio.get_running_loop()
        self.start_mqtt()
        server = await asyncio.start_server(self.handle, host, port)
        log.info("Tuya 3.3 emulator %s (%s, %s) on %s:%d", self.spec.id, self.spec.cls, self.dev_id, host, port)
        self._report("boot")
        tasks = [server.serve_forever()]
        if os.environ.get("TUYA_BROADCAST", "1") == "1":
            try:
                ip = socket.gethostbyname(socket.gethostname())
                tasks.append(self.broadcast(ip))
            except OSError:
                pass
        await asyncio.gather(*tasks)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=os.environ.get("DEVICE_ID"))
    ap.add_argument("--devices-yaml", default=os.environ.get("DEVICES_YAML", str(DEFAULT_DEVICES)))
    ap.add_argument("--mqtt", default=os.environ.get("MQTT_HOST"))
    ap.add_argument("--port", type=int, default=6668)
    ap.add_argument("--fail-p", type=float, default=float(os.environ.get("FAIL_P", "0.02")))
    args = ap.parse_args()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s %(message)s")
    spec = next(s for s in load_devices(args.devices_yaml) if s.id == args.device)
    dev = EmulatedDevice(spec, sandbox_local_key(spec.backend.get("device_id", spec.id)), args.mqtt, args.fail_p)
    asyncio.run(dev.serve(port=args.port))


if __name__ == "__main__":
    main()
