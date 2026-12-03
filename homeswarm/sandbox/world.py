"""HIL world server (docs/04 L3, docs/16 §8): physics + occupants of `real_home_v1` in real time.

The world runs the *same* JAX simulator, but agents are absent from it: device state comes
from the emulated Tuya devices (what the real runtime commanded over the LAN), and the world
feeds raw sensor signals to the virtual ESP32 nodes. Occupants still override devices through
"wall switches / remotes", which the world pushes to the device emulators (and, for the IR AC,
only to the physics — exactly the open-loop problem of docs/12).

Back-channel topics (never read by the HomeSwarm runtime):
  sandbox/clock (retained), sandbox/raw/<zone>, sandbox/truth, sandbox/dev/<id>/{state,physical}
"Real-world" topics a real home would also have:
  hs/env/weather (forecast service), hs/env/power_main (CT clamp)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import random
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import paho.mqtt.client as mqtt

from homeswarm.core.constants import ACTIVITIES
from homeswarm.core.devices import (
    command_to_dps,
    decode_action,
    dps_to_state,
    encode_state_action,
    load_devices,
)
from homeswarm.sim import house_gen, scenarios
from homeswarm.sim.appliances import RICE_COOKER_W, TV_W
from homeswarm.sim.env import HomeSwarmEnv

log = logging.getLogger("world")
ROOT = Path(__file__).resolve().parents[2]
IR_LOSS_P = 0.02


class World:
    def __init__(self, speed: float, days: int, seed: int, scenario: str | None, mqtt_host: str, out_dir: Path):
        self.speed = speed
        p, meta = house_gen.real_home(days=days, seed=seed)
        if scenario:
            p = scenarios.apply(p, scenarios.load(scenario))
        # the network is real now: disable the simulated network/fault model inside the world
        p = house_gen.replace(p, fault_training=False, p_loss=0.0, sensor_dropout_p=0.0)
        self.meta = meta
        self.p = jax.tree_util.tree_map(jnp.asarray, p)
        self.env = HomeSwarmEnv(random_start=False)
        self.step_fn = jax.jit(self.env.step)
        self.key = jax.random.PRNGKey(seed)
        self.key, k = jax.random.split(self.key)
        _, self.st = jax.jit(self.env.reset)(k, self.p)
        self.specs = {s.id: s for s in load_devices(ROOT / "configs/home/real_home_v1/devices.yaml")}
        self.slot_of: dict[str, tuple[int, int]] = {}
        for z, ids in enumerate(meta.device_ids):
            for d, dev_id in enumerate(ids):
                self.slot_of[dev_id] = (z, d)
        self.monitors = {s.physics["monitors"]: s.id for s in self.specs.values() if s.physics.get("monitors")}
        self.inbox: queue.Queue[dict] = queue.Queue()
        self.kpi = {k: 0.0 for k in ("energy_kwh", "cost", "tdh", "vdh", "overrides", "lan_switches", "arrivals",
                                     "antic", "ir_lost", "peak_w")}
        self.p15: list[float] = []
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.truth_log = (self.out / "world_truth.jsonl").open("a")
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="world")
        self.c.on_connect = lambda cl, *_: cl.subscribe("sandbox/dev/+/state", qos=1)
        self.c.on_message = lambda _c, _u, m: self.inbox.put(json.loads(m.payload))
        self.c.connect_async(mqtt_host, 1883)
        self.c.loop_start()

    # ------------------------------------------------------------ LAN → physics
    def _apply_lan(self) -> None:
        st = self.st
        on, lvl, aux, since = (np.array(st.dev_on), np.array(st.dev_level), np.array(st.dev_aux),
                               np.array(st.since_switch))
        changed = False
        while not self.inbox.empty():
            msg = self.inbox.get()
            dev_id = msg["id"]
            spec = self.specs.get(dev_id)
            if spec is None or dev_id not in self.slot_of or msg.get("source") == "boot":
                continue
            z, d = self.slot_of[dev_id]
            if spec.cls == "ac":
                if random.random() < IR_LOSS_P:  # IR frame never reached the AC
                    self.kpi["ir_lost"] += 1
                    continue
            new = dps_to_state(spec, msg["dps"])
            if spec.cls == "plug":
                continue
            if new.on != on[z, d] or abs(new.level - lvl[z, d]) > 1e-3 or abs(new.aux - aux[z, d]) > 1e-3:
                on[z, d], lvl[z, d] = new.on, (new.level if (new.on or spec.cls == "curtain") else lvl[z, d])
                aux[z, d] = new.aux if spec.cls == "lamp" else aux[z, d]
                since[z, d] = 0.0
                self.kpi["lan_switches"] += 1
                changed = True
        if changed:
            self.st = st._replace(dev_on=jnp.asarray(on), dev_level=jnp.asarray(lvl), dev_aux=jnp.asarray(aux),
                                  since_switch=jnp.asarray(since))

    # ------------------------------------------------------------ physics → devices / sensors
    def _publish_overrides(self, prev_on: np.ndarray, prev_lvl: np.ndarray) -> None:
        on, lvl, aux = np.array(self.st.dev_on), np.array(self.st.dev_level), np.array(self.st.dev_aux)
        for dev_id, (z, d) in self.slot_of.items():
            spec = self.specs[dev_id]
            if on[z, d] == prev_on[z, d] and abs(lvl[z, d] - prev_lvl[z, d]) < 1e-3:
                continue
            if spec.cls == "ac":
                log.info("occupant used the AC remote in %s (IR open loop: runtime is not told)", spec.zone)
                continue
            from homeswarm.core.devices import DeviceState

            a = encode_state_action(spec.cls, DeviceState(bool(on[z, d]), float(lvl[z, d]), float(aux[z, d])))
            cmd = decode_action(spec.cls, a) or {}
            if spec.cls == "lamp" and not on[z, d]:
                cmd = {"on": False}
            dps = command_to_dps(spec, cmd)
            if spec.cls == "curtain":
                dps[spec.backend["dp_map"].get("position_state", "3")] = dps.get(spec.backend["dp_map"]["position"])
            self.c.publish(f"sandbox/dev/{dev_id}/physical", json.dumps({"dps": dps, "source": "user"}), qos=1)
            log.info("occupant override %s → %s", dev_id, cmd)

    def _publish_meters(self, info: dict) -> None:
        appl_on = np.array(info["appl_on"])
        fan_w = np.array(info["fan_w"])
        p_ac_z = np.array(info["p_ac_z"])
        for dev_id, spec in self.specs.items():
            if spec.cls not in ("plug", "fan"):
                continue
            w = 0.0
            app = spec.physics.get("appliance")
            if app == "tv":
                w = TV_W * appl_on[0]
            elif app == "rice_cooker":
                w = RICE_COOKER_W * appl_on[1] + 40.0
            elif app == "ac_monitor":
                z, _ = self.slot_of[spec.physics["monitors"]]
                w = float(p_ac_z[z])
            elif spec.cls == "fan":
                z, d = self.slot_of[dev_id]
                w = float(fan_w[z, d])
            self.c.publish(f"sandbox/dev/{dev_id}/physical",
                           json.dumps({"dps": {"19": int(round(w * 10)), "18": int(w / 0.22)}, "source": "meter"}))

    def tick(self) -> dict:
        self._apply_lan()
        prev_on, prev_lvl = np.array(self.st.dev_on), np.array(self.st.dev_level)
        self.key, k = jax.random.split(self.key)
        _, self.st, _r, _d, info = self.step_fn(k, self.st, jnp.zeros((8, 6), jnp.int32), self.p)
        info = jax.tree_util.tree_map(np.asarray, info)
        self._publish_overrides(prev_on, prev_lvl)
        self._publish_meters(info)
        t = int(self.st.t)
        for k2 in ("energy_kwh", "cost", "tdh", "vdh", "overrides", "arrivals", "antic"):
            self.kpi[k2] += float(info[k2])
        self.p15.append(float(info["p_total_w"]))
        if len(self.p15) >= 15:
            self.kpi["peak_w"] = max(self.kpi["peak_w"], float(np.mean(self.p15[-15:])))
        # raw sensors per zone → virtual ESP32 nodes
        p = self.p
        block = np.array(info["sense_block"])
        for z, zid in enumerate(self.meta.zone_ids):
            raw = {"zone": zid, "t": t, "pir": bool(info["pir"][z]), "mmwave": bool(info["raw_mmwave"][z]),
                   "mmw_energy": float(info["raw_energy"][z]),
                   "temp_c": float(info["raw_temp"][z]) if bool(p.has_temp[z]) else None,
                   "rh": float(info["raw_rh"][z]) if bool(p.has_temp[z]) else None,
                   "lux": float(info["raw_lux"][z]) if bool(p.has_lux[z]) else None,
                   "door": bool(info["raw_door"][z]), "act_p_m2s": block[z, 8:18].round(4).tolist(),
                   "has": {"pir": bool(p.has_pir[z]), "mmwave": bool(p.has_mmwave[z])}}
            self.c.publish(f"sandbox/raw/{zid}", json.dumps(raw))
        sim_min = t
        w = {"t_out": float(info["t_out"]), "ghi": float(info["ghi"]), "rh_out": float(info["rh_out"]),
             "t_out_fc": float(info["t_out_fc"]), "ghi_fc": float(info["ghi_fc"])}
        self.c.publish("hs/env/weather", json.dumps(w), retain=True)
        self.c.publish("hs/env/power_main", json.dumps({"w": float(info["p_total_w"])}), retain=True)
        self.c.publish("sandbox/clock", json.dumps({"sim_min": sim_min, "wall": time.time(), "speed": self.speed,
                                                    "dow0": 0}), retain=True)
        truth = self._truth(info, sim_min)
        self.c.publish("sandbox/truth", json.dumps(truth))
        if t % 5 == 0:
            self.truth_log.write(json.dumps(truth) + "\n")
            self.truth_log.flush()
        return truth

    def _truth(self, info: dict, sim_min: int) -> dict:
        st = self.st
        zones = []
        occ_zone = np.array(st.zone)
        acts = np.array(st.activity)
        mask = np.array(self.p.occ_mask)
        for z, zid in enumerate(self.meta.zone_ids):
            here = [ACTIVITIES[int(acts[o])] for o in range(len(mask)) if mask[o] and occ_zone[o] == z]
            zones.append({"id": zid, "t_air": round(float(st.t_air[z]), 2), "lux": round(float(info["lux"][z]), 1),
                          "people": len(here), "activities": here, "td": round(float(info["td_z"][z]), 3),
                          "vd": round(float(info["vd_z"][z]), 3)})
        devs = {}
        on, lvl = np.array(st.dev_on), np.array(st.dev_level)
        for dev_id, (z, d) in self.slot_of.items():
            devs[dev_id] = {"on": bool(on[z, d]), "level": round(float(lvl[z, d]), 3),
                            "cls": int(np.array(self.p.dev_class)[z, d])}
        away = int(sum(1 for o in range(len(mask)) if mask[o] and occ_zone[o] < 0))
        return {"sim_min": sim_min, "minute_of_day": sim_min % 1440, "day": sim_min // 1440,
                "t_out": round(float(info["t_out"]), 2), "p_total_w": round(float(info["p_total_w"]), 1),
                "zones": zones, "devices": devs, "away": away, "kpi": {k: round(v, 4) for k, v in self.kpi.items()},
                "wall": time.time()}

    def run(self, max_minutes: int | None = None) -> None:
        period = 60.0 / self.speed
        nxt = time.time()
        n = 0
        log.info("world running real_home_v1 at ×%.0f (%.2f s per sim minute)", self.speed, period)
        while max_minutes is None or n < max_minutes:
            truth = self.tick()
            n += 1
            if n % 60 == 0:
                log.info("day %d %02d:%02d  T_out=%.1f  P=%.0fW  kpi=%s", truth["day"], truth["minute_of_day"] // 60,
                         truth["minute_of_day"] % 60, truth["t_out"], truth["p_total_w"], truth["kpi"])
            nxt += period
            time.sleep(max(0.0, nxt - time.time()))
            if time.time() - nxt > 5 * period:
                nxt = time.time()  # fell behind: do not try to catch up in a burst


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=float(os.environ.get("SPEED", "30")))
    ap.add_argument("--days", type=int, default=int(os.environ.get("DAYS", "14")))
    ap.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")))
    ap.add_argument("--scenario", default=os.environ.get("SCENARIO") or None)
    ap.add_argument("--mqtt", default=os.environ.get("MQTT_HOST", "mosquitto"))
    ap.add_argument("--out", default=os.environ.get("OUT_DIR", "/data"))
    args = ap.parse_args()
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(name)s: %(message)s")
    World(args.speed, args.days, args.seed, args.scenario, args.mqtt, Path(args.out)).run()


if __name__ == "__main__":
    main()
