"""Safety shield M10 (docs/03 §5, docs/11 M10).

Layer 1 is a *deterministic action mask* computed with the same code in sim (jax.numpy) and
on peers (numpy). Policies apply it before the softmax; the runtime re-applies it right
before actuation (defense in depth) and logs every intervention for the audit trail.
Rules live in ``configs/shield/rules.yaml`` so they can be reviewed and unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from homeswarm.core.constants import ACTIONS_PER_CLASS, DC, DEVICE_CLASSES, N_ACTIONS

DEFAULT_RULES = Path(__file__).resolve().parents[2] / "configs" / "shield" / "rules.yaml"


@dataclass(frozen=True)
class ShieldConfig:
    ac_min_on_min: float = 5.0
    ac_min_off_min: float = 3.0
    ac_min_change_interval_min: float = 2.0
    ac_setpoint_min_c: int = 22
    ac_setpoint_max_c: int = 28
    curtain_min_interval_min: float = 5.0
    curtain_frozen_in_sleep: bool = True
    lamp_presence_threshold: float = 0.7
    lamp_night_start_min: int = 18 * 60
    lamp_night_end_min: int = 6 * 60
    override_hold_min: float = 30.0
    power_hard_cap_w: float = 3500.0

    @staticmethod
    def from_yaml(path: str | Path = DEFAULT_RULES) -> ShieldConfig:
        p = Path(path)
        if not p.exists():
            return ShieldConfig()
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        flat: dict[str, Any] = {}
        for group, rules in d.get("rules", {}).items():
            for k, v in rules.items():
                flat[f"{group}_{k}"] = v
        flat.update({k: v for k, v in d.items() if k != "rules"})
        fields = set(ShieldConfig.__dataclass_fields__)
        return ShieldConfig(**{k: v for k, v in flat.items() if k in fields})


def _valid_table() -> np.ndarray:
    """VALID[class, action] — capability mask before any rule."""
    t = np.zeros((len(DEVICE_CLASSES), N_ACTIONS), dtype=bool)
    for name, n in ACTIONS_PER_CLASS.items():
        t[DC[name], :n] = True
    return t


VALID = _valid_table()


def action_mask(
    xp: Any,
    cfg: ShieldConfig,
    dev_class: Any,  # int [..., D]
    available: Any,  # bool [..., D]
    hold: Any,  # bool [..., D] — user override hold active
    min_since_switch: Any,  # float [..., D]
    dev_on: Any,  # bool [..., D]
    presence_p: Any,  # float [...]  (per zone)
    minute_of_day: Any,  # float [...] or scalar
    sleep_mode: Any,  # bool [...]
    over_power_cap: Any,  # bool [...]
) -> Any:
    """Boolean mask [..., D, N_ACTIONS]; action 0 (no-op) is always allowed."""
    valid = xp.asarray(VALID)[dev_class]  # [..., D, A]
    a = xp.arange(N_ACTIONS)
    is_lamp = (dev_class == DC["lamp"])[..., None]
    is_curt = (dev_class == DC["curtain"])[..., None]
    is_ac = (dev_class == DC["ac"])[..., None]
    since = min_since_switch[..., None]
    on = dev_on[..., None]

    only_noop = (~available | hold)[..., None]
    # AC: rate limit, min on/off, power cap blocks turning ON
    ac_block_all = is_ac & (since < cfg.ac_min_change_interval_min)
    ac_block_off = is_ac & on & (since < cfg.ac_min_on_min) & (a == 1)
    ac_block_on = is_ac & ~on & ((since < cfg.ac_min_off_min) | over_power_cap[..., None, None]) & (a >= 2)
    # Curtain: rate limit and frozen during sleep
    sleep = sleep_mode[..., None, None]
    curt_block = is_curt & ((since < cfg.curtain_min_interval_min) | (sleep & cfg.curtain_frozen_in_sleep))
    # Lamp: occupied at night (not sleeping) → brightness 0 forbidden (actions 1..3)
    mod = minute_of_day
    night = (mod >= cfg.lamp_night_start_min) | (mod < cfg.lamp_night_end_min)
    lamp_rule = (presence_p > cfg.lamp_presence_threshold) & night & ~sleep_mode
    lamp_block = is_lamp & lamp_rule[..., None, None] & (a >= 1) & (a <= 3)

    blocked = only_noop | ac_block_all | ac_block_off | ac_block_on | curt_block | lamp_block
    mask = valid & ~(blocked & (a > 0))
    return mask


def project(xp: Any, actions: Any, mask: Any) -> tuple[Any, Any]:
    """Replace masked actions by no-op. Returns (safe_actions, intervened[bool])."""
    ok = xp.take_along_axis(mask, actions[..., None], axis=-1)[..., 0]
    return xp.where(ok, actions, 0), ~ok


@dataclass
class AuditEntry:
    ts: str
    zone: str
    device: str
    proposed: int
    executed: int
    rule: str


def explain(cfg: ShieldConfig, cls: str, a: int, available: bool, hold: bool, since: float, on: bool) -> str:
    """Human-readable reason for an intervention (runtime audit log)."""
    if not available:
        return "device_unavailable"
    if hold:
        return "user_override_hold"
    if cls == "ac":
        if since < cfg.ac_min_change_interval_min:
            return "ac_rate_limit"
        if on and a == 1:
            return "ac_min_on"
        if not on and a >= 2:
            return "ac_min_off_or_power_cap"
    if cls == "curtain":
        return "curtain_rate_limit_or_sleep"
    if cls == "lamp":
        return "lamp_dark_while_occupied_at_night"
    return "capability"
