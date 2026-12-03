"""Device Abstraction Layer (docs/12 §4).

A policy only sees *capabilities* and a canonical :class:`DeviceState`
``(on, level, aux)`` in [0, 1]; it never sees brands or Tuya DP codes. The same
encode/decode functions are used by the runtime ``tuya_bridge`` and by the sandbox
device emulators, so the DP mapping is exercised end to end.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

from homeswarm.core.constants import (
    AC_SETPOINTS_C,
    CURTAIN_POS_PCT,
    DC,
    LAMP_BRI_PCT,
    LAMP_CCT_K,
)


@dataclass(frozen=True)
class DeviceSpec:
    id: str
    zone: str
    cls: str  # lamp | curtain | ac | fan | plug
    capabilities: Mapping[str, Any] = field(default_factory=dict)
    physics: Mapping[str, Any] = field(default_factory=dict)
    backend: Mapping[str, Any] = field(default_factory=dict)
    shield: Mapping[str, Any] = field(default_factory=dict)
    controllable: bool = True

    @property
    def class_index(self) -> int:
        return DC[self.cls]


@dataclass(frozen=True)
class DeviceState:
    """Canonical state. lamp: level=bri/100, aux=cct norm. curtain: level=closed fraction.
    ac: level=setpoint norm (22..28). fan/plug: on only. ``power_w`` if metered."""

    on: bool = False
    level: float = 0.0
    aux: float = 0.0
    power_w: float = 0.0
    available: bool = True

    def as_vec(self) -> tuple[float, float, float, float]:
        return (float(self.on), self.level, self.aux, 0.0)


@dataclass(frozen=True)
class Command:
    device: str
    on: bool | None = None
    bri_pct: int | None = None
    cct_k: int | None = None
    position_pct: int | None = None  # curtain, percent closed
    setpoint_c: int | None = None
    source: str = "agent"


@dataclass(frozen=True)
class CommandResult:
    ok: bool
    state: DeviceState | None = None
    error: str | None = None


class Device(Protocol):
    spec: DeviceSpec

    def apply(self, cmd: Command) -> CommandResult: ...

    def read_state(self) -> DeviceState: ...


# ------------------------------------------------------------------ action decoding
def decode_action(cls: str, a: int) -> dict[str, Any] | None:
    """Map a per-slot categorical action to a command dict (None = no-op)."""
    if a <= 0:
        return None
    if cls == "lamp":
        bi, ci = divmod(a - 1, len(LAMP_CCT_K))
        bri = LAMP_BRI_PCT[bi]
        return {"on": bri > 0, "bri_pct": bri, "cct_k": LAMP_CCT_K[ci]}
    if cls == "curtain":
        return {"position_pct": CURTAIN_POS_PCT[a - 1]}
    if cls == "ac":
        if a == 1:
            return {"on": False}
        return {"on": True, "setpoint_c": AC_SETPOINTS_C[a - 2]}
    if cls == "fan":
        return {"on": a == 2}
    return None


def encode_state_action(cls: str, st: DeviceState) -> int:
    """Inverse of :func:`decode_action` for logging/imitation (closest action)."""
    if cls == "lamp":
        bri = st.level * 100 if st.on else 0.0
        bi = min(range(len(LAMP_BRI_PCT)), key=lambda i: abs(LAMP_BRI_PCT[i] - bri))
        cct = 2700 + st.aux * 3300
        ci = min(range(len(LAMP_CCT_K)), key=lambda i: abs(LAMP_CCT_K[i] - cct))
        return 1 + bi * len(LAMP_CCT_K) + ci
    if cls == "curtain":
        pi = min(range(len(CURTAIN_POS_PCT)), key=lambda i: abs(CURTAIN_POS_PCT[i] - st.level * 100))
        return 1 + pi
    if cls == "ac":
        if not st.on:
            return 1
        sp = 22 + st.level * 6
        return 2 + min(range(len(AC_SETPOINTS_C)), key=lambda i: abs(AC_SETPOINTS_C[i] - sp))
    if cls == "fan":
        return 2 if st.on else 1
    return 0


# ------------------------------------------------------------------ Tuya DP mapping
def _scale(x: float, lo: float, hi: float, src_lo: float, src_hi: float) -> int:
    f = (x - src_lo) / (src_hi - src_lo)
    return int(round(lo + max(0.0, min(1.0, f)) * (hi - lo)))


def _unscale(v: float, lo: float, hi: float, dst_lo: float, dst_hi: float) -> float:
    f = (v - lo) / (hi - lo)
    return dst_lo + max(0.0, min(1.0, f)) * (dst_hi - dst_lo)


def command_to_dps(spec: DeviceSpec, cmd: Mapping[str, Any]) -> dict[str, Any]:
    """Command dict → Tuya DP values using ``backend.dp_map`` / ``backend.scale``."""
    be = spec.backend
    dp = be.get("dp_map", {})
    sc = be.get("scale", {})
    out: dict[str, Any] = {}
    if spec.cls == "lamp":
        if "on" in cmd:
            out[dp.get("on", "switch_led")] = bool(cmd["on"])
        if "mode" in dp and ("cct_k" in cmd or cmd.get("bri_pct")):
            out[dp["mode"]] = "white"
        if cmd.get("bri_pct"):
            lo, hi = sc.get("bri", [10, 1000])
            out[dp.get("bri", "bright_value_v2")] = _scale(cmd["bri_pct"], lo, hi, 0, 100)
        if "cct_k" in cmd:
            lo, hi = sc.get("cct", [0, 1000])
            out[dp.get("cct", "temp_value_v2")] = _scale(cmd["cct_k"], lo, hi, 2700, 6000)
    elif spec.cls == "curtain":
        if "position_pct" in cmd:
            # Tuya percent_control is percent OPEN on most motors.
            out[dp.get("position", "percent_control")] = 100 - int(cmd["position_pct"])
    elif spec.cls in ("fan", "plug"):
        if "on" in cmd:
            out[dp.get("on", "switch_1")] = bool(cmd["on"])
    elif spec.cls == "ac":
        # IR blaster (Tuya `wnykq`): DP 201 carries a send_ir JSON. Real codesets send learned/raw
        # codes; the sandbox codeset encodes the remote state as "AC|power=1|temp=24".
        power = int(bool(cmd.get("on", True)))
        key1 = f"AC|power={power}"
        if cmd.get("setpoint_c") is not None:
            key1 += f"|temp={int(cmd['setpoint_c'])}"
        out[dp.get("ir_send", "201")] = json.dumps(
            {"control": "send_ir", "head": "", "key1": key1, "type": 0, "delay": 300}
        )
    return out


def parse_ir_code(raw: Any) -> dict[str, int] | None:
    """Decode the sandbox IR codeset back into {power, temp}."""
    try:
        msg = json.loads(raw) if isinstance(raw, str) else raw
        key1 = str(msg["key1"])
    except (ValueError, KeyError, TypeError):
        return None
    if not key1.startswith("AC|"):
        return None
    out: dict[str, int] = {}
    for part in key1.split("|")[1:]:
        k, _, v = part.partition("=")
        out[k] = int(v)
    return out


def dps_to_state(spec: DeviceSpec, dps: Mapping[str, Any], prev: DeviceState | None = None) -> DeviceState:
    """Tuya DP status dict → canonical state (for IR/AC uses the last *commanded* state)."""
    be = spec.backend
    dp = be.get("dp_map", {})
    sc = be.get("scale", {})
    p = prev or DeviceState()
    power = p.power_w
    pw_key = dp.get("power", "cur_power")
    if pw_key in dps:
        power = float(dps[pw_key]) / 10.0  # 0.1 W units
    if spec.cls == "lamp":
        on = bool(dps.get(dp.get("on", "switch_led"), p.on))
        lo, hi = sc.get("bri", [10, 1000])
        braw = dps.get(dp.get("bri", "bright_value_v2"))
        level = _unscale(float(braw), lo, hi, 0, 100) / 100.0 if braw is not None else p.level
        lo, hi = sc.get("cct", [0, 1000])
        craw = dps.get(dp.get("cct", "temp_value_v2"))
        aux = (_unscale(float(craw), lo, hi, 2700, 6000) - 2700) / 3300 if craw is not None else p.aux
        return DeviceState(on, level if on else level, aux, power)
    if spec.cls == "curtain":
        key = dp.get("position_state", "percent_state")
        raw = dps.get(key, dps.get(dp.get("position", "percent_control")))
        closed = (100 - float(raw)) / 100.0 if raw is not None else p.level
        return DeviceState(closed > 0.0, closed, 0.0, power)
    if spec.cls in ("fan", "plug"):
        on = bool(dps.get(dp.get("on", "switch_1"), p.on))
        return DeviceState(on, float(on), 0.0, power)
    if spec.cls == "ac":
        code = parse_ir_code(dps.get(dp.get("ir_send", "201")))
        if code is not None:
            on = bool(code.get("power", p.on))
            sp = float(code.get("temp", 22 + p.level * 6))
            return DeviceState(on, (sp - 22) / 6.0, 0.0, power)
        return DeviceState(p.on, p.level, p.aux, power)
    return p


# ------------------------------------------------------------------ YAML loading
def _yaml_key(k: object) -> str:
    if k is True:
        return "on"
    if k is False:
        return "off"
    return str(k)


def load_devices(path: str | Path) -> list[DeviceSpec]:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    specs = []
    for d in doc["devices"]:
        be = dict(d.get("backend", {}))
        if "dp_map" in be:
            # YAML 1.1 parses a bare `on:` key as boolean True — normalise back to "on"/"off"
            be["dp_map"] = {_yaml_key(k): str(v) for k, v in be["dp_map"].items()}
        d = {**d, "backend": be}
        specs.append(
            DeviceSpec(
                id=d["id"],
                zone=d["zone"],
                cls=d["class"],
                capabilities=d.get("capabilities", {}),
                physics=d.get("physics", {}),
                backend=d.get("backend", {}),
                shield=d.get("shield", {}),
                controllable=bool(d.get("controllable", d["class"] != "plug")),
            )
        )
    return specs
