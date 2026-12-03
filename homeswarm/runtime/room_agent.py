"""Room Agent as it runs on a compute peer (docs/02 §2).

Builds the *same* observation as the simulator (``core.obs_builder`` + ``core.estimators``)
from the Home Field Map and the device bridge, runs the policy (numpy actor or RBC fallback),
applies the shield mask again right before actuation, and replicates its small state through
the CRDT so another peer can take over *warm* after a failover.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from homeswarm.agents import rbc
from homeswarm.core import estimators as est
from homeswarm.core import obs_builder as ob
from homeswarm.core import shield
from homeswarm.core.constants import (
    ACT,
    ACTIVITIES,
    DC,
    DEFAULT_W,
    LUX_TARGET,
    MAX_DEV_PER_ZONE,
    MAX_NEIGHBORS,
    N_ACT_CLASSES,
)
from homeswarm.core.devices import DeviceSpec, DeviceState, decode_action
from homeswarm.core.field_map import FieldMap

log = logging.getLogger("room-agent")
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="tuya-io")
SENSE_DEFAULT = np.array([27.0, 65.0, 100.0, 0.5, 1, 0, 0, 0] + [1.0 / N_ACT_CLASSES] * N_ACT_CLASSES)
_LUX_T = np.array([LUX_TARGET[a][0] for a in ACTIVITIES])
_SHORT = np.zeros(N_ACT_CLASSES, bool)
_SHORT[[ACT["toilet"], ACT["enter_leave"], ACT["idle_other"]]] = True
STATE_FIELD = "agent_state"
SUMMARY_FIELD = "zone_summary"
SENSE_FIELD = "sense"


@dataclass
class Context:
    """Per-minute inputs shared by all agents on a peer."""

    sim_min: float  # absolute minutes since t0 (sandbox: world clock; real: wall clock)
    minute_of_day: float
    day_of_week: int
    tariff_mult: float
    price_mult: float
    over_power_cap: bool
    weather: dict[str, float]
    now_ms: int
    speed: float = 1.0  # sim seconds per wall second (sandbox ×60; real home ×1)


@dataclass
class SlotState:
    spec: DeviceSpec | None
    bel: DeviceState = field(default_factory=DeviceState)
    last_switch_min: float = -1e9
    hold_until_min: float = -1e9
    last_cmd: dict[str, Any] | None = None
    off_power_since: float | None = None


class RoomAgent:
    def __init__(self, zone: str, zone_index: int, neighbors: list[str], slots: list[DeviceSpec | None],
                 fmap: FieldMap, bridge: Any, policy: Any, shield_cfg: shield.ShieldConfig, peer: str,
                 monitors: dict[str, str] | None = None, half_life_s: float = 300.0, shadow: bool = False):
        self.zone, self.zone_index = zone, zone_index
        self.neighbors = neighbors[:MAX_NEIGHBORS]
        self.slots = [SlotState(s) for s in (slots + [None] * MAX_DEV_PER_ZONE)[:MAX_DEV_PER_ZONE]]
        self.fmap, self.bridge, self.policy, self.cfg, self.peer = fmap, bridge, policy, shield_cfg, peer
        self.monitors = monitors or {}  # ac device id → plug id measuring it (M13 baseline)
        self.half_life_s = half_life_s
        self.habit = np.full(24, 0.3)
        self.comfort_debt = 0.0
        self.t_pref_est = est.PREF_PRIOR_C
        self.lux_mult_est = 1.0
        self.last_override_min = -1000.0
        self.presence_prev = 0.3
        self.shadow = shadow
        self.last_shadow: list[int] | None = None
        self.stats = {"steps": 0, "shield": 0, "overrides": 0, "commands": 0, "cmd_fail": 0, "shadow_slots": 0,
                      "shadow_agree": 0, "shadow_would_shield": 0}

    # ---------------------------------------------------------------- warm failover
    def export_state(self) -> tuple[float, ...]:
        v = [*self.habit.tolist(), self.comfort_debt, self.t_pref_est, self.lux_mult_est, self.last_override_min]
        for s in self.slots:
            v += [s.last_switch_min, s.hold_until_min, float(s.bel.on), s.bel.level, s.bel.aux]
        return tuple(float(x) for x in v)

    def import_state(self, v: tuple[float, ...]) -> None:
        self.habit = np.asarray(v[:24])
        self.comfort_debt, self.t_pref_est, self.lux_mult_est, self.last_override_min = v[24:28]
        for i, s in enumerate(self.slots):
            o = 28 + 5 * i
            s.last_switch_min, s.hold_until_min = v[o], v[o + 1]
            s.bel = DeviceState(bool(v[o + 2] > 0.5), v[o + 3], v[o + 4], s.bel.power_w)

    def restore_from_map(self) -> bool:
        r = self.fmap.read(self.zone, STATE_FIELD)
        if r is None or not isinstance(r.value, tuple):
            return False
        self.import_state(r.value)
        return True

    # ---------------------------------------------------------------- sensing
    def _sense(self, now_ms: int, speed: float) -> np.ndarray:
        r = self.fmap.read(self.zone, SENSE_FIELD, now_ms)
        if r is None or not isinstance(r.value, tuple) or r.age_s * speed > 300:
            v = SENSE_DEFAULT.copy()
            v[3] = 0.5 if r is None else v[3]
            return v
        v = np.asarray(r.value, dtype=float)
        bad = ~np.isfinite(v)
        v[bad] = SENSE_DEFAULT[bad]
        return v

    def _poll_devices(self, now_min: float) -> int:
        """Read device states; changes we did not command are user overrides (docs/03 §4)."""
        n_ov = 0
        polled = [s for s in self.slots if s.spec is not None and s.spec.controllable and s.spec.cls != "ac"]
        reads = dict(zip([s.spec.id for s in polled], _POOL.map(lambda s: self.bridge.read(s.spec.id), polled),
                         strict=True))
        for s in self.slots:
            if s.spec is None or not s.spec.controllable:
                continue
            if s.spec.cls == "ac":
                n_ov += self._m13_ac(s, now_min)
                continue
            st = reads.get(s.spec.id)
            if st is None:
                continue
            changed = st.on != s.bel.on or abs(st.level - s.bel.level) > 0.02
            if changed and now_min - s.last_switch_min > 0.5:
                n_ov += 1
                s.hold_until_min = now_min + self.cfg.override_hold_min
                s.last_switch_min = now_min
                self.last_override_min = now_min
                if s.spec.cls == "lamp":
                    darker = st.level < s.bel.level or not st.on
                    self.lux_mult_est = float(np.clip(self.lux_mult_est * (0.9 if darker else 1.1), 0.5, 2.0))
            s.bel = st
        return n_ov

    def _m13_ac(self, s: SlotState, now_min: float) -> int:
        """AC state estimator baseline: plug power vs. believed IR state → desync/override."""
        plug = self.monitors.get(s.spec.id) if s.spec else None
        if plug is None:
            return 0
        pst = self.bridge.read(plug)
        if pst is None:
            return 0
        s.bel = DeviceState(s.bel.on, s.bel.level, s.bel.aux, pst.power_w)
        if not s.bel.on and pst.power_w > 100 and now_min - s.last_switch_min > 1:
            s.bel = DeviceState(True, s.bel.level, 0.0, pst.power_w)  # someone used the physical remote
            s.hold_until_min = now_min + self.cfg.override_hold_min
            s.last_switch_min = self.last_override_min = now_min
            return 1
        if s.bel.on and pst.power_w < 5:
            s.off_power_since = s.off_power_since or now_min
            if now_min - s.off_power_since > 10:  # fan would draw > 5 W if on
                s.bel = DeviceState(False, s.bel.level, 0.0, pst.power_w)
                s.last_switch_min = self.last_override_min = now_min
                return 1
        else:
            s.off_power_since = None
        return 0

    # ---------------------------------------------------------------- observation
    def observe(self, ctx: Context) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        v = self._sense(ctx.now_ms, ctx.speed)
        presence = float(v[3])
        act_p = v[8:18]
        w = np.asarray(DEFAULT_W, dtype=np.float32)
        glob = ob.global_features(
            np, np.float32(ctx.minute_of_day), np.int32(ctx.day_of_week), np.float32(ctx.tariff_mult),
            np.float32(ctx.price_mult), np.float32(ctx.weather.get("t_out", 28.0)),
            np.float32(ctx.weather.get("ghi", 0.0)), np.float32(ctx.weather.get("t_out_fc", 28.0)),
            np.float32(ctx.weather.get("ghi_fc", 0.0)), np.float32(ctx.weather.get("rh_out", 75.0)), w)
        occ_fc = est.habit_forecast(np, self.habit[None, :], np.array([ctx.minute_of_day]))[0]
        lux_tgt = _LUX_T[int(np.argmax(act_p))] * self.lux_mult_est
        # neighbours from the Home Field Map (with pheromone decay)
        vals = np.zeros((MAX_NEIGHBORS, 6))
        ages = np.full(MAX_NEIGHBORS, 6000.0)
        valid = np.zeros(MAX_NEIGHBORS, bool)
        for k, nb in enumerate(self.neighbors):
            r = self.fmap.read(nb, SUMMARY_FIELD, ctx.now_ms)
            if r is not None and isinstance(r.value, tuple):
                vals[k] = r.value
                ages[k] = r.age_s * ctx.speed  # wall → sim seconds
                valid[k] = True
        vals = ob.neighbor_decay(np, vals, ages, self.half_life_s, np.full(1, v[0])[0], True)
        house_pres = max([presence] + [float(x) for x in vals[valid, 0]])
        mode = est.infer_mode(np, np.array(act_p[ACT["sleep"]]), np.array(house_pres), w[2] > 1.5)
        zone = ob.zone_features(np, np.float32(v[0]), np.float32(v[1]), np.float32(v[2]), np.float32(presence),
                                v[4:8], act_p, occ_fc, np.float32(self.comfort_debt), np.float32(self.t_pref_est),
                                np.float32(lux_tgt), np.float32(min(ctx.sim_min - self.last_override_min, 1000.0)),
                                mode)
        neigh = ob.neighbor_features(np, vals[:, 0], vals[:, 3], vals[:, 1], vals[:, 2], vals[:, 4:6],
                                     np.minimum(ages, 6000.0), valid)
        cls = np.array([DC[s.spec.cls] if s.spec else 0 for s in self.slots])
        on = np.array([s.bel.on for s in self.slots])
        lvl = np.array([s.bel.level for s in self.slots])
        aux = np.array([s.bel.aux if s.spec else 0.394 for s in self.slots])
        avail = np.array([self.bridge.available.get(s.spec.id, True) if s.spec else True for s in self.slots])
        since = np.array([min(ctx.sim_min - s.last_switch_min, 1e4) for s in self.slots])
        power = np.array([s.bel.power_w if s.spec and s.spec.cls in ("ac", "fan") else 0.0 for s in self.slots])
        dev = ob.device_features(np, cls, on, lvl, aux, avail, since, power)
        obs = ob.assemble(np, glob, zone, neigh, dev).astype(np.float32)
        hold = np.array([ctx.sim_min < s.hold_until_min for s in self.slots])
        sleep = act_p[ACT["sleep"]] > 0.5
        mask = shield.action_mask(np, self.cfg, cls[None], avail[None], hold[None], since[None], on[None],
                                  np.array([presence]), np.array([ctx.minute_of_day]), np.array([sleep]),
                                  np.array([ctx.over_power_cap]))[0]
        info = {"presence": presence, "temp": float(v[0]), "act_p": act_p, "fan_on": bool(
            any(s.bel.on for s in self.slots if s.spec and s.spec.cls == "fan")), "valid_nb": int(valid.sum())}
        return obs, mask, info

    # ---------------------------------------------------------------- act
    def step(self, ctx: Context) -> dict[str, Any]:
        n_ov = self._poll_devices(ctx.sim_min)
        obs, mask, info = self.observe(ctx)
        a_rbc = rbc.rbc_ha(np, obs[None])[0]
        if self.policy is None:
            a = a_rbc
            policy_name = "rbc_ha"
        else:
            a_pol = self.policy.act(obs[None], mask[None])[0]
            policy_name = self.policy.meta.get("version", "M6")
            if self.shadow:
                # L4 shadow mode (docs/04, docs/16 §9): the policy only *proposes*; RBC executes.
                a_rbc_safe, _ = shield.project(np, a_rbc, mask)
                # agreement on the *intended device state* (no-op = keep current state), per controllable slot
                for i, s in enumerate(self.slots):
                    if s.spec is None or not s.spec.controllable:
                        continue
                    self.stats["shadow_slots"] += 1
                    self.stats["shadow_agree"] += int(self._intent_close(s, int(a_pol[i]), int(a_rbc_safe[i])))
                self.stats["shadow_would_shield"] += int((~np.take_along_axis(mask, a_pol[:, None], -1)[:, 0]).sum())
                self.last_shadow = a_pol.tolist()
                a = a_rbc
                policy_name = f"shadow:{policy_name}"
            else:
                a = a_pol
        safe, intervened = shield.project(np, a, mask)  # defense in depth: re-check before actuation
        audit = []
        for i, s in enumerate(self.slots):
            if intervened[i] and a[i] > 0 and s.spec is not None:
                self.stats["shield"] += 1
                audit.append({"device": s.spec.id, "proposed": int(a[i]), "executed": 0,
                              "rule": shield.explain(self.cfg, s.spec.cls, int(a[i]),
                                                     bool(self.bridge.available.get(s.spec.id, True)),
                                                     ctx.sim_min < s.hold_until_min,
                                                     ctx.sim_min - s.last_switch_min, s.bel.on)})
            if s.spec is None or safe[i] == 0:
                continue
            cmd = decode_action(s.spec.cls, int(safe[i]))
            if cmd is None or self._same(s, cmd):
                continue
            res = self.bridge.apply(s.spec.id, cmd)
            self.stats["commands"] += 1
            if res.ok:
                prev = s.bel
                if s.spec.cls == "ac":  # IR is open loop: belief = command
                    on = bool(cmd.get("on", prev.on))
                    lvl = (cmd["setpoint_c"] - 22) / 6.0 if "setpoint_c" in cmd else prev.level
                    s.bel = DeviceState(on, lvl, 0.0, prev.power_w)
                elif res.state is not None:
                    s.bel = res.state
                s.last_switch_min = ctx.sim_min
                s.last_cmd = cmd
            else:
                self.stats["cmd_fail"] += 1
        # estimators shared with the simulator
        hour = int(ctx.minute_of_day // 60) % 24
        self.habit = est.habit_update(np, self.habit[None, :], np.array([hour]), np.array([info["presence"]]))[0]
        disc = float(est.comfort_estimate(np, info["presence"], info["temp"], self.t_pref_est, float(info["fan_on"])))
        self.comfort_debt = float(est.comfort_debt_update(np, self.comfort_debt, disc))
        if n_ov:
            self.stats["overrides"] += n_ov
        self.stats["steps"] += 1
        # publish zone summary + agent state to the Home Field Map
        is_l = [s for s in self.slots if s.spec and s.spec.cls == "lamp"]
        is_ac = [s for s in self.slots if s.spec and s.spec.cls == "ac"]
        summary = (info["presence"], info["temp"], self.comfort_debt,
                   info["presence"] * float((info["act_p"] * _SHORT).sum()),
                   float(any(s.bel.on for s in is_ac)),
                   float(sum(s.bel.level if s.bel.on else 0.0 for s in is_l) / max(len(is_l), 1)))
        delta = {}
        delta.update(self.fmap.write(self.zone, SUMMARY_FIELD, tuple(float(x) for x in summary), 1.0))
        delta.update(self.fmap.write(self.zone, STATE_FIELD, self.export_state(), 1.0))
        return {"zone": self.zone, "actions": safe.tolist(), "audit": audit, "delta": delta, "policy": policy_name,
                "overrides": n_ov, "presence": info["presence"], "temp": info["temp"],
                "intent": {s.spec.id: s.last_cmd for s in self.slots if s.spec and s.last_cmd}}

    @staticmethod
    def _intent(s: SlotState, a: int) -> tuple[bool, float]:
        """(on, level) the device would end up in after action ``a`` (0 = keep current belief)."""
        cmd = decode_action(s.spec.cls, a) if s.spec is not None else None
        if not cmd:
            return s.bel.on, s.bel.level if s.bel.on else 0.0
        if "position_pct" in cmd:
            return cmd["position_pct"] > 0, cmd["position_pct"] / 100
        on = bool(cmd.get("on", s.bel.on))
        if "bri_pct" in cmd:
            return on, cmd["bri_pct"] / 100
        if "setpoint_c" in cmd:
            return on, (cmd["setpoint_c"] - 22) / 6
        return on, float(on)

    def _intent_close(self, s: SlotState, a1: int, a2: int) -> bool:
        (on1, l1), (on2, l2) = self._intent(s, a1), self._intent(s, a2)
        if on1 != on2:
            return False
        if not on1:
            return True
        tol = {"lamp": 0.26, "curtain": 0.26, "ac": 1.01 / 6}.get(s.spec.cls if s.spec else "", 1.0)
        return abs(l1 - l2) <= tol

    @staticmethod
    def _same(s: SlotState, cmd: dict[str, Any]) -> bool:
        b = s.bel
        if "on" in cmd and bool(cmd["on"]) != b.on:
            return False
        if s.spec is not None and s.spec.cls == "lamp" and cmd.get("bri_pct"):
            return math.isclose(b.level, cmd["bri_pct"] / 100, abs_tol=0.02) and math.isclose(
                2700 + b.aux * 3300, cmd["cct_k"], abs_tol=60)
        if "position_pct" in cmd:
            return math.isclose(b.level, cmd["position_pct"] / 100, abs_tol=0.02)
        if "setpoint_c" in cmd:
            return math.isclose(22 + b.level * 6, cmd["setpoint_c"], abs_tol=0.3)
        return "on" in cmd
