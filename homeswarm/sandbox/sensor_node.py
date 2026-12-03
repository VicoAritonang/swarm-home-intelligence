"""Virtual ESP32-S3 sensor node (docs/12 §3) — the "firmware" in Python.

Receives raw physical signals for its zone(s) from the HIL world, runs the on-node models
(M1 presence fusion baseline — the identical ``core.estimators`` code the simulator uses;
M2-S output is passed through from the simulator's perception surrogate until the trained
student exists; M9-L baseline anomaly score) and publishes MessagePack *semantic events*
(``hs/sense/<zone>/<node>/event``) over MQTT. Raw radar/audio never leave the node.

Graceful degradation L-C (docs/02 §1): if no compute peer has been heard for ``fallback_s``,
the node switches its zone lamps by a local presence rule through the Tuya LAN API.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

from homeswarm.core import estimators as est
from homeswarm.core import schemas
from homeswarm.core.devices import load_devices
from homeswarm.core.hlc import HLClock
from homeswarm.core.schemas import Topics
from homeswarm.runtime.bus import MqttBus

log = logging.getLogger("node")
ROOT = Path(__file__).resolve().parents[2]


class SensorNode:
    def __init__(self, node: str, zones: list[str], mqtt_host: str, keys_file: str | None, fallback_s: float = 10.0):
        self.node, self.zones = node, zones
        self.clock = HLClock(node)
        self.presence = {z: 0.3 for z in zones}
        self.prev_temp: dict[str, float | None] = {z: None for z in zones}
        self.last_peer = time.time()
        self.fallback_s = fallback_s
        self.fallback_active = False
        self.bus = MqttBus(mqtt_host, client_id=f"node-{node}")
        for z in zones:
            self.bus.subscribe(f"sandbox/raw/{z}", self.on_raw)
        self.bus.subscribe("hs/sys/peer_alive/+", lambda k, p: setattr(self, "last_peer", time.time()))
        self.bridge = None
        self.lamps: dict[str, list[str]] = {z: [] for z in zones}
        if keys_file and Path(keys_file).exists():
            from homeswarm.runtime.tuya_bridge import TuyaBridge

            specs = [s for s in load_devices(ROOT / "configs/home/real_home_v1/devices.yaml") if s.zone in zones]
            self.bridge = TuyaBridge(specs, TuyaBridge.load_keys(keys_file), timeout_s=1.5)
            for s in specs:
                if s.cls == "lamp":
                    self.lamps[s.zone].append(s.id)
        self.sent = 0
        self.bytes = 0

    def on_raw(self, _key: str, payload: bytes) -> None:
        r = json.loads(payload)
        z = r["zone"]
        has_pir, has_mmw = r["has"]["pir"], r["has"]["mmwave"]
        # --- M1 baseline presence fusion (identical to the simulator) ---
        p = float(est.presence_update(np, np.float64(self.presence[z]), np.bool_(r["pir"]), np.bool_(r["mmwave"]),
                                      np.bool_(has_pir), np.bool_(has_mmw)))
        self.presence[z] = p
        n_est = est.n_est_from(np, np.array([p]), np.array([r["mmw_energy"]]))[0]
        # --- M9-L baseline: abrupt temperature jump or door while nobody is detected ---
        t = r["temp_c"]
        jump = abs(t - self.prev_temp[z]) if (t is not None and self.prev_temp[z] is not None) else 0.0
        self.prev_temp[z] = t
        anomaly = min(1.0, jump / 2.0) if t is not None else 0.0
        if r["door"] and p < 0.2:
            anomaly = 1.0
        body = {"node": self.node, "zone": z, "ts": list(self.clock.now().to_tuple()), "presence_p": round(p, 4),
                "n_est": [round(float(x), 4) for x in n_est], "act_p": r["act_p_m2s"], "temp_c": t, "rh": r["rh"],
                "lux": r["lux"], "pir": r["pir"], "door": r["door"], "anomaly": round(anomaly, 3),
                "model": "M1-baseline-0.1/M2S-surrogate"}
        raw = schemas.encode(schemas.SEMANTIC_EVENT, body)
        self.bus.publish(Topics.sense(z, self.node), raw)
        self.sent += 1
        self.bytes += len(raw)
        self._fallback(z, p)

    def _fallback(self, zone: str, presence: float) -> None:
        silent = time.time() - self.last_peer > self.fallback_s
        if silent != self.fallback_active:
            self.fallback_active = silent
            log.warning("L-C local fallback %s", "ACTIVE (no compute peer)" if silent else "off (peers back)")
            self.bus.publish(f"hs/sys/node_mode/{self.node}", json.dumps({"fallback": silent}).encode())
        if silent and self.bridge is not None:
            for lamp in self.lamps.get(zone, []):
                want = presence > 0.5
                if self.bridge.state[lamp].on != want:
                    self.bridge.apply(lamp, {"on": want, "bri_pct": 75, "cct_k": 2700} if want else {"on": False})

    def run(self) -> None:
        while True:
            time.sleep(5)
            self.bus.publish(Topics.heartbeat(self.node), schemas.encode(schemas.HEARTBEAT, {
                "node": self.node, "seq": self.sent, "kind": "esp32-s3-virtual", "events_sent": self.sent,
                "bytes_sent": self.bytes, "fallback": self.fallback_active}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", default=os.environ.get("NODE_ID", "node-a"))
    ap.add_argument("--zones", default=os.environ.get("ZONES", "Z1"))
    ap.add_argument("--mqtt", default=os.environ.get("MQTT_HOST", "mosquitto"))
    ap.add_argument("--keys", default=os.environ.get("TUYA_KEYS"))
    args = ap.parse_args()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s: %(message)s")
    SensorNode(args.node, args.zones.split(","), args.mqtt, args.keys).run()


if __name__ == "__main__":
    main()
