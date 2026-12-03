"""HomeSwarm compute-peer daemon (docs/02 §1–§7, Phase 4).

Responsibilities of every peer (there is no master):

* heartbeat on Zenoh every 1 s (resources + capacity); liveness of others from their heartbeats
* agent placement with weighted HRW; failover when an owner is silent for detect_s + takeover_s
  (3 s + 2 s), *warm* thanks to agent state replicated in the Home Field Map
* Home Field Map CRDT: ingest ESP32 semantic events (MQTT), gossip deltas (Zenoh) every 1 s and
  full anti-entropy every 15 s
* run owned Room Agents each (sim) minute; the Energy Agent is just another HRW-placed agent
* audit log of shield interventions, telemetry

Configuration via environment variables (see ``deploy/compose/sandbox.yml``).
"""

from __future__ import annotations

import json
import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from homeswarm.agents.policy_np import NumpyPolicy
from homeswarm.core import estimators as est
from homeswarm.core import placement, schemas
from homeswarm.core.devices import DeviceSpec, load_devices
from homeswarm.core.field_map import Cell, FieldMap, delta_from_wire, delta_to_wire
from homeswarm.core.hlc import HLC, HLClock
from homeswarm.core.schemas import Topics
from homeswarm.core.shield import ShieldConfig
from homeswarm.runtime.bus import MqttBus, ZenohBus
from homeswarm.runtime.registry import Registry, RegistryError, load_public
from homeswarm.runtime.room_agent import SENSE_FIELD, Context, RoomAgent
from homeswarm.runtime.tuya_bridge import TuyaBridge

log = logging.getLogger("peer")
ROOT = Path(__file__).resolve().parents[2]
TOU = np.ones(24)
TOU[[22, 23, 0, 1, 2, 3, 4, 5]] = 0.7
TOU[17:22] = 1.6


class Clock:
    """Sim clock from the sandbox world (``sandbox/clock``) or the wall clock on a real home."""

    def __init__(self) -> None:
        self.sim_min0: float | None = None
        self.wall0 = time.time()
        self.speed = 1.0
        self.dow0 = 0

    def on_clock(self, _k: str, payload: bytes) -> None:
        m = json.loads(payload)
        self.sim_min0, self.wall0, self.speed, self.dow0 = m["sim_min"], m["wall"], m["speed"], m.get("dow0", 0)

    def now(self) -> tuple[float, float, int]:
        if self.sim_min0 is None:  # real deployment: wall clock, local time
            lt = time.localtime()
            mod = lt.tm_hour * 60 + lt.tm_min + lt.tm_sec / 60
            return time.time() / 60.0, mod, lt.tm_wday
        sim = self.sim_min0 + (time.time() - self.wall0) * self.speed / 60.0
        return sim, sim % 1440, int(self.dow0 + sim // 1440) % 7


class Peer:
    def __init__(self) -> None:
        env = os.environ
        self.node = env.get("NODE_ID", "peer_a")
        self.capacities: dict[str, float] = json.loads(env.get("PEERS", '{"peer_a":2.0,"peer_b":1.5,"peer_c":1.0}'))
        self.detect_s = float(env.get("DETECT_S", "3"))
        self.takeover_s = float(env.get("TAKEOVER_S", "2"))
        home_dir = Path(env.get("HOME_DIR", ROOT / "configs/home/real_home_v1"))
        self.home = yaml.safe_load((home_dir / "home.yaml").read_text(encoding="utf-8"))
        self.specs = load_devices(home_dir / "devices.yaml")
        self.tariff = TOU if self.home.get("tariff") == "tou" else np.ones(24)
        self.p_cap = float(self.home.get("p_cap_w", 1980))
        self.clock = HLClock(self.node)
        self.fmap = FieldMap(self.node, self.clock)
        self.sim_clock = Clock()
        self.shield_cfg = ShieldConfig.from_yaml(env.get("SHIELD_RULES", ROOT / "configs/shield/rules.yaml"))
        keys = TuyaBridge.load_keys(env["TUYA_KEYS"]) if env.get("TUYA_KEYS") else {}
        self.bridge = TuyaBridge(self.specs, keys)
        self.shadow = False
        self.policy, self.policy_meta = self._load_policy()
        self.weather: dict[str, float] = {}
        self.power_main = 0.0
        self.price_level = 2
        self.last_hb: dict[str, float] = {}
        self.peer_info: dict[str, dict[str, Any]] = {}
        self.owned: dict[str, RoomAgent | str] = {}
        self.agents = self._build_agents()
        self.lock = threading.RLock()
        self.seq = 0
        self.last_minute = -1
        self.started = time.time()
        self.stats = {"failovers": 0, "map_merges": 0, "events_in": 0, "minutes": 0, "steps_late": 0}
        self.tele_path = Path(env.get("TELEMETRY_DIR", "/tmp")) / f"{self.node}.jsonl"
        self.tele_path.parent.mkdir(parents=True, exist_ok=True)
        listen = [f"tcp/0.0.0.0:{env.get('ZENOH_PORT', '7447')}"]
        connect = [e for e in env.get("ZENOH_CONNECT", "").split(",") if e]
        self.z = ZenohBus(listen=listen, connect=connect)
        self.m = MqttBus(env.get("MQTT_HOST", "mosquitto"), client_id=f"peer-{self.node}")
        self._subscribe()

    # ---------------------------------------------------------------- setup
    def _load_policy(self) -> tuple[NumpyPolicy | None, dict[str, Any]]:
        if os.environ.get("POLICY", "auto") == "rbc":
            return None, {"model": "rbc_ha"}
        reg_dir = os.environ.get("REGISTRY_DIR")
        trusted_dir = os.environ.get("TRUSTED_KEYS")
        if not reg_dir or not trusted_dir:
            return None, {"model": "rbc_ha", "reason": "no registry configured"}
        trusted = {p.stem: load_public(p) for p in Path(trusted_dir).glob("*.pub")}
        try:
            path, manifest = Registry(reg_dir, trusted).latest(os.environ.get("POLICY_MODEL", "M6-room-agent"))
        except (RegistryError, FileNotFoundError) as e:
            log.warning("no verified policy (%s) → falling back to RBC", e)
            return None, {"model": "rbc_ha", "reason": str(e)}
        pol = NumpyPolicy.load(path)
        pol.meta["version"] = f"{manifest['model_id']}@{manifest['version']}"
        gate = manifest.get("gate", {})
        self.shadow = os.environ.get("POLICY_MODE", "auto") == "shadow" or not gate.get("passed", False)
        log.info("loaded signed policy %s (signer %s) → %s mode (gate: %s)", pol.meta["version"], manifest["signer"],
                 "SHADOW" if self.shadow else "ACTIVE", gate)
        return pol, manifest

    def _build_agents(self) -> dict[str, dict[str, Any]]:
        zones = [z["id"] for z in self.home["zones"]]
        nb: dict[str, list[str]] = {z: [] for z in zones}
        for a, b in self.home["adjacency"]:
            nb[a].append(b)
            nb[b].append(a)
        slots: dict[str, list[DeviceSpec]] = {z: [] for z in zones}
        monitors = {}
        for s in self.specs:
            if s.physics.get("appliance") == "ac_monitor":
                monitors[s.physics["monitors"]] = s.id
                continue
            slots[s.zone].append(s)
        agents = {f"room:{z}": {"zone": z, "index": i, "neighbors": sorted(nb[z]), "slots": slots[z],
                                "monitors": monitors} for i, z in enumerate(zones)}
        agents["energy"] = {"zone": None}
        return agents

    def _subscribe(self) -> None:
        self.z.subscribe(Topics.HEARTBEAT_ALL, self._on_heartbeat)
        self.z.subscribe(Topics.MAP_DELTA, self._on_map)
        self.z.subscribe(Topics.ENERGY_PRICE, self._on_price)
        self.m.subscribe(Topics.SENSE_ALL, self._on_sense)
        self.m.subscribe("sandbox/clock", self.sim_clock.on_clock)
        self.m.subscribe("hs/env/weather", lambda k, p: self.weather.update(json.loads(p)))
        self.m.subscribe("hs/env/power_main", lambda k, p: setattr(self, "power_main", json.loads(p)["w"]))

    # ---------------------------------------------------------------- handlers
    def _on_heartbeat(self, key: str, payload: bytes) -> None:
        try:
            msg = schemas.decode(payload, schemas.HEARTBEAT)
        except schemas.SchemaError:
            return
        if msg["node"] != self.node:
            with self.lock:
                self.last_hb[msg["node"]] = time.time()
                self.peer_info[msg["node"]] = msg

    def _on_map(self, key: str, payload: bytes) -> None:
        msg = schemas.decode(payload, schemas.MAP_DELTA)
        if msg["node"] == self.node:
            return
        with self.lock:
            self.stats["map_merges"] += self.fmap.merge(delta_from_wire(msg["rows"]))

    def _on_price(self, key: str, payload: bytes) -> None:
        self.price_level = int(schemas.decode(payload, schemas.PRICE)["level"])

    def _on_sense(self, key: str, payload: bytes) -> None:
        """ESP32 semantic event → CRDT register (zone, 'sense', node) with the node's own HLC."""
        try:
            m = schemas.decode(payload, schemas.SEMANTIC_EVENT)
        except schemas.SchemaError:
            return
        nan = float("nan")
        vec = (m.get("temp_c", nan), m.get("rh", nan), m.get("lux", nan), m["presence_p"], *m["n_est"], *m["act_p"])
        vec = tuple(nan if v is None else float(v) for v in vec)
        ts = HLC.from_tuple(m["ts"])
        with self.lock:
            self.fmap.merge({(m["zone"], SENSE_FIELD, m["node"]): Cell(vec, 1.0, ts, m["node"])})
            self.stats["events_in"] += 1

    # ---------------------------------------------------------------- loops
    def heartbeat(self) -> None:
        self.seq += 1
        load1 = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
        mem_free = 0.0
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable"):
                    mem_free = float(line.split()[1]) / 1024
        except OSError:
            pass
        body = {"node": self.node, "seq": self.seq, "capacity": self.capacities.get(self.node, 1.0),
                "load1": load1, "ram_free_mb": mem_free, "roles": sorted(self.owned), "ts": time.time(),
                "policy": self.policy_meta.get("model_id", self.policy_meta.get("model"))}
        self.z.publish(Topics.heartbeat(self.node), schemas.encode(schemas.HEARTBEAT, body))
        self.m.publish(f"hs/sys/peer_alive/{self.node}", json.dumps({"ts": time.time()}).encode())

    def alive_peers(self, now: float) -> set[str]:
        with self.lock:
            alive = {p for p, t in self.last_hb.items() if now - t < self.detect_s + self.takeover_s}
        return alive | {self.node}

    def rebalance(self, now: float) -> None:
        alive = self.alive_peers(now)
        assign = placement.assign(self.agents, self.capacities, alive)
        mine = {a for a, p in assign.items() if p == self.node}
        for a in sorted(mine - set(self.owned)):
            spec = self.agents[a]
            if spec["zone"] is None:
                self.owned[a] = "energy"
            else:
                ag = RoomAgent(spec["zone"], spec["index"], spec["neighbors"], spec["slots"], self.fmap, self.bridge,
                               self.policy, self.shield_cfg, self.node, monitors=spec["monitors"],
                               shadow=self.shadow)
                warm = ag.restore_from_map()
                self.owned[a] = ag
            prev = placement.owner(a, self.capacities, set(self.capacities))  # preferred owner
            dead = sorted(set(self.capacities) - alive)
            if now - self.started > self.detect_s + self.takeover_s and prev != self.node:
                self.stats["failovers"] += 1
                silent = max((now - self.last_hb.get(d, now) for d in dead), default=0.0)
                evt = {"node": self.node, "event": "takeover", "agent": a, "dead": dead,
                       "warm": bool(spec["zone"] is None or warm), "silent_s": round(silent, 2), "ts": now}
                log.warning("TAKEOVER %s (dead=%s, silent %.1fs, warm=%s)", a, dead, silent, evt["warm"])
                self.z.publish(Topics.PLACEMENT, schemas.encode(schemas.PLACEMENT, evt))
        for a in sorted(set(self.owned) - mine):
            log.info("release %s → %s", a, assign[a])
            del self.owned[a]
            self.z.publish(Topics.PLACEMENT, schemas.encode(schemas.PLACEMENT, {
                "node": self.node, "event": "release", "agent": a, "to": assign[a], "ts": now}))

    def gossip(self, since_ms: int, full: bool = False) -> None:
        with self.lock:
            delta = self.fmap.state() if full else self.fmap.delta_since(since_ms)
        if delta:
            self.z.publish(Topics.MAP_DELTA, schemas.encode(schemas.MAP_DELTA, {"node": self.node,
                                                                                "rows": delta_to_wire(delta)}))

    def minute(self, sim_min: float, mod: float, dow: int) -> None:
        tariff = float(self.tariff[int(mod // 60) % 24])
        ctx = Context(sim_min, mod, dow, tariff, est.SHADOW_MULT[self.price_level], self.power_main > self.p_cap,
                      self.weather, self.clock.physical_ms(), speed=self.sim_clock.speed)
        for a, ag in sorted(self.owned.items()):
            if ag == "energy":
                lvl = int(est.price_level(np, tariff, self.power_main, self.p_cap))
                self.price_level = lvl
                self.z.publish(Topics.ENERGY_PRICE, schemas.encode(schemas.PRICE, {
                    "level": lvl, "multiplier": est.SHADOW_MULT[lvl], "tariff": tariff, "ts": time.time()}))
                continue
            assert isinstance(ag, RoomAgent)
            t0 = time.perf_counter()
            out = ag.step(ctx)
            dt_ms = (time.perf_counter() - t0) * 1000
            for row in out["audit"]:
                self.z.publish(Topics.AUDIT, schemas.encode(schemas.AUDIT, {"node": self.node, "zone": ag.zone,
                                                                            **row, "policy_ver": out["policy"]}))
            self.z.publish(Topics.intent(ag.zone), schemas.encode(schemas.INTENT, {
                "zone": ag.zone, "agent": a, "actions": out["actions"], "node": self.node, "step_ms": round(dt_ms, 1),
                "presence": out["presence"], "temp": out["temp"], "overrides": out["overrides"], "sim_min": sim_min}))
        self.stats["minutes"] += 1

    def telemetry(self) -> None:
        lat = self.bridge.stats["latency_ms"]
        body = {"node": self.node, "owned": sorted(self.owned), "stats": self.stats,
                "bridge": {k: v for k, v in self.bridge.stats.items() if k != "latency_ms"},
                "tuya_latency_ms_p50": float(np.median(lat)) if lat else None,
                "tuya_latency_ms_p99": float(np.percentile(lat, 99)) if lat else None,
                "map_cells": len(self.fmap.cells), "zenoh_bytes_out": self.z.bytes_out,
                "agents": {a: ag.stats for a, ag in self.owned.items() if isinstance(ag, RoomAgent)},
                "alive": sorted(self.alive_peers(time.time())), "policy": self.policy_meta.get("version",
                                                                                               self.policy_meta.get("model")),
                "mode": "shadow" if (self.policy is not None and self.shadow) else "active",
                "ts": time.time()}
        self.z.publish(Topics.TELEMETRY, schemas.encode(schemas.TELEMETRY, body))
        with self.tele_path.open("a") as f:
            f.write(json.dumps(body) + "\n")

    def run(self) -> None:
        stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda *_: stop.set())
        log.info("peer %s up; policy=%s", self.node, self.policy_meta.get("version", self.policy_meta.get("model")))
        t_hb = t_gossip = t_full = t_tele = 0.0
        last_gossip_ms = 0
        while not stop.is_set():
            now = time.time()
            if now - t_hb >= 1.0:
                self.heartbeat()
                t_hb = now
            if now - self.started > self.detect_s:  # startup grace: learn who is alive first
                self.rebalance(now)
            if now - t_gossip >= 1.0:
                ms = self.clock.physical_ms()
                self.gossip(last_gossip_ms - 2000)
                last_gossip_ms = ms
                t_gossip = now
            if now - t_full >= 15.0:
                self.gossip(0, full=True)
                t_full = now
            sim_min, mod, dow = self.sim_clock.now()
            if self.sim_clock.sim_min0 is not None and int(sim_min) != self.last_minute and now - self.started > 4:
                if self.last_minute >= 0 and int(sim_min) - self.last_minute > 1:
                    self.stats["steps_late"] += int(sim_min) - self.last_minute - 1
                self.last_minute = int(sim_min)
                self.minute(sim_min, mod, dow)
            if now - t_tele >= 5.0:
                self.telemetry()
                t_tele = now
            time.sleep(0.05)
        self.z.close()
        self.m.close()


def main() -> None:
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    Peer().run()


if __name__ == "__main__":
    main()
