"""Standard scenario suite SC-01..SC-11 on the `real_home_v1` preset (docs/04 §7, docs/15 §11).

Scenario configs live in ``configs/sim/scenario/scXX_*.yaml``; this module turns them into
batched :class:`EnvParams` (``n`` stochastic replicas with different occupant/weather seeds).
SC-12 (voice "sleep mode") needs the M11 goal translator (Phase 6) and is not part of v1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from homeswarm.core.constants import ACT, PERSONAS
from homeswarm.sim import house_gen
from homeswarm.sim.types import EnvParams

ROOT = Path(__file__).resolve().parents[2]
SCEN_DIR = ROOT / "configs" / "sim" / "scenario"
PEER_IDX = {"peer_a": 0, "peer_b": 1, "peer_c": 2}


def _t(s: str) -> int:
    """'D1T19:00' → step index (eval episodes start Monday 00:00)."""
    d, _, hm = s.partition("T")
    h, m = hm.split(":")
    return (int(d[1:]) - 1) * 1440 + int(h) * 60 + int(m)


def load(name: str) -> dict:
    files = sorted(SCEN_DIR.glob(f"{name.lower()}*.yaml"))
    if not files:
        raise FileNotFoundError(name)
    return yaml.safe_load(files[0].read_text(encoding="utf-8"))


def apply(p: EnvParams, sc: dict) -> EnvParams:
    a = {f: np.array(getattr(p, f), copy=True) for f in EnvParams._fields}
    for f in sc.get("faults", {}).get("scheduled", []):
        if f["type"] == "node_crash":
            i = PEER_IDX[f["node"]]
            a["crash_sched"][i] = [_t(f["start"]), _t(f["start"]) + f["duration_min"]]
        elif f["type"] == "partition":
            a["partition_sched"][:] = [_t(f["start"]), _t(f["start"]) + f["duration_min"]]
            a["peer_group"][:] = f.get("groups", [0, 0, 1])
        elif f["type"] == "pir_stuck":
            a["pir_stuck_zone"] = np.int32(int(f["zone"][1:]) - 1)
            a["pir_stuck_sched"][:] = [_t(f["start"]), _t(f["start"]) + f["duration_min"]]
        elif f["type"] == "door_open":
            a["door_open_sched"][:] = [_t(f["start"]), _t(f["start"]) + f["duration_min"]]
    for k, v in sc.get("set", {}).items():
        a[k] = np.asarray(v, dtype=a[k].dtype).reshape(a[k].shape) if np.ndim(v) else np.asarray(v, a[k].dtype)
    if "guests" in sc:
        g = sc["guests"]
        a["guests"] = np.int32(g["n"])
        a["guest_sched"][:] = [_t(g["start"]), _t(g["start"]) + g["duration_min"]]
    if "early_return" in sc:  # SC-04: shorter office day → earlier unexpected arrival
        pi = PERSONAS.index("office")
        a["dur_mu"][pi, 1:3, ACT["away"]] = np.log(sc["early_return"]["away_median_min"])
    if "occupant_pref" in sc:  # SC-09: a newcomer with extreme hidden preference
        o = sc["occupant_pref"]
        a["t_pref"][0] = o["t_pref"]
        a["band"][0] = o["band"]
    if not sc.get("random_faults", False):
        a["fault_training"] = np.bool_(False)
    return EnvParams(**a)


def build(name: str, n: int = 32, seed: int = 100) -> tuple[EnvParams, list, int]:
    sc = load(name)
    days = int(sc.get("days", 2))
    out, metas = [], []
    for i in range(n):
        p, m = house_gen.real_home(days=days, seed=seed + i, personas=sc.get("occupants", {}).get("personas"),
                                   tariff=sc.get("tariff"))
        out.append(apply(p, sc))
        m.name = f"{sc['name']}-{i}"
        metas.append(m)
    return house_gen.stack(out), metas, days
