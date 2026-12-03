"""Batched evaluation of a policy on a set of towers → per-building daily KPIs (docs/22 §5)."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.tower import rbc
from homeswarm.tower import spec as S
from homeswarm.tower.env import TowerEnv, time_features

SUM_KEYS = ("cost", "kwh", "dissat_ph", "iaq_ph", "visual_ph", "override", "wait_ph", "ev_unmet", "switch",
            "pool_missing_h", "tank_low", "curtailed_kwh", "occ_ph", "dissat_units_ph", "dissat_public_ph",
            "shield", "pv_kw", "ac_kw_units", "ac_kw_public", "light_kw", "fan_kw", "ev_kw", "pump_kw", "elev_kw",
            "empty_ac_kw", "over_kw")
STEP_H = S.DT_S / 3600.0


def rbc_policy(name: str) -> Callable:
    fn = rbc.POLICIES[name]
    return lambda key, obs, st, p: fn(p, st, time_features(p, st.t))


def make_rollout(policy: Callable, env: TowerEnv, steps: int, trace: bool = False):
    def one(p, key):
        k0, k1 = jax.random.split(key)
        obs, st = env.reset(k0, p)

        def body(carry, _):
            obs, st, k = carry
            k, ka, ke = jax.random.split(k, 3)
            a = policy(ka, obs, st, p)
            obs2, st2, r, d, info = env.step(ke, st, a, p)
            out = {k_: info[k_].astype(jnp.float32) for k_ in SUM_KEYS}
            out["p_grid"] = info["p_grid"]
            out["reward"] = (r * p.amask).sum()
            if trace:
                out.update({k_: info[k_] for k_ in ("z_t_air", "z_people", "z_light", "z_ac_on", "z_pd", "z_co2",
                                                    "price", "t_out", "soc", "tank", "bess_kw", "load_kw",
                                                    "wait_s")})
                out["actions"] = a
            return (obs2, st2, k), out

        _, tr = jax.lax.scan(body, (obs, st, k1), None, steps)
        return tr

    return jax.jit(jax.vmap(one))


def kpis(tr: dict, steps: int) -> dict[str, np.ndarray]:
    """Per-building daily KPIs from a rollout trace (leading dim = buildings)."""
    days = steps / S.STEPS_PER_DAY
    s = {k: np.asarray(tr[k]).sum(1) for k in SUM_KEYS}
    out = {
        "Cost_day": s["cost"] / days, "kWh_day": s["kwh"] / days, "Peak_kw": np.asarray(tr["p_grid"]).max(1),
        "Dissat_ph_day": s["dissat_ph"] / days, "IAQ_ph_day": s["iaq_ph"] / days, "Visual_ph_day": s["visual_ph"] / days,
        "Override_day": s["override"] / days, "Wait_ph_day": s["wait_ph"] / days, "EV_unmet_kwh_day": s["ev_unmet"] / days,
        "Switch_day": s["switch"] / days, "Pool_missing_h_day": s["pool_missing_h"] / days,
        "Tank_low_h_day": s["tank_low"] * STEP_H / days, "Curtailed_kwh_day": s["curtailed_kwh"] / days,
        "Dissat_pct": 100 * s["dissat_ph"] / np.maximum(s["occ_ph"], 1e-6),
        "Dissat_units_ph_day": s["dissat_units_ph"] / days, "Dissat_public_ph_day": s["dissat_public_ph"] / days,
        "PV_kwh_day": s["pv_kw"] * STEP_H / days, "Return_day": np.asarray(tr["reward"]).sum(1) / days,
        "Shield_day": s["shield"] / days,
    }
    for k in ("ac_kw_units", "ac_kw_public", "light_kw", "fan_kw", "ev_kw", "pump_kw", "elev_kw", "empty_ac_kw"):
        out[f"E_{k[:-3]}_kwh_day"] = s[k] * STEP_H / days
    out["Over_kwh_day"] = s["over_kw"] * STEP_H / days
    return out


def evaluate(policy: Callable, params, steps: int, seed: int = 0, env: TowerEnv | None = None,
             chunk: int = 8) -> dict[str, np.ndarray]:
    env = env or TowerEnv()
    fn = make_rollout(policy, env, steps)
    n = np.asarray(params.zmask).shape[0]
    outs = []
    for i in range(0, n, chunk):
        sub = jax.tree_util.tree_map(lambda x, i=i: jnp.asarray(x[i: i + chunk]), params)
        keys = jax.random.split(jax.random.PRNGKey(seed + i), min(chunk, n - i))
        outs.append(kpis(jax.device_get(fn(sub, keys)), steps))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def towerscore(kpi: dict[str, np.ndarray], ref: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-building ratio to a reference policy on the same buildings/seeds (lower = better, 1 = ref)."""
    delta = {"Cost_day": 1000.0, "Peak_kw": 1.0, "Dissat_ph_day": 1.0, "IAQ_ph_day": 1.0, "Visual_ph_day": 1.0,
             "Wait_ph_day": 0.1}
    comp = {k: (kpi[k] + delta[k]) / (ref[k] + delta[k]) for k in S.TOWERSCORE_KPIS}
    comp["TowerScore"] = np.mean(np.stack([comp[k] for k in S.TOWERSCORE_KPIS]), 0)
    return comp
