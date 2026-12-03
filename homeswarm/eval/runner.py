"""Batched evaluation: run a policy on a batch of houses and collect KPIs (docs/05 §2, docs/16 §2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.sim.env import HomeSwarmEnv, Obs
from homeswarm.sim.types import EnvParams

PolicyFn = Callable[[Any, Obs], Any]

KPI_KEYS = ("energy_kwh", "cost", "tdh", "vdh", "overrides", "switches", "shield", "arrivals", "antic",
            "occ_zone_min", "bytes", "failover", "presence_mae")


def make_eval(policy: PolicyFn, steps: int, env: HomeSwarmEnv | None = None, record: tuple[str, ...] = ()):
    env = env or HomeSwarmEnv(random_start=False)

    def one_house(key, p: EnvParams):
        k0, k1 = jax.random.split(key)
        obs, st = env.reset(k0, p)

        def body(carry, k):
            st, obs, acc = carry
            ka, ke = jax.random.split(k)
            a = policy(ka, obs)
            obs2, st2, r, done, info = env.step(ke, st, a, p)
            acc = {kk: acc[kk] + info[kk] for kk in KPI_KEYS} | {"active_min": acc["active_min"] + info["active_frac"]}
            rec = {"p_total_w": info["p_total_w"], **{kk: info[kk] for kk in record}}
            return (st2, obs2, acc), rec

        acc0 = {k: jnp.float32(0.0) for k in KPI_KEYS} | {"active_min": jnp.float32(0.0)}
        (st, _, acc), rec = jax.lax.scan(body, (st, obs, acc0), jax.random.split(k1, steps))
        # 15-minute average peak per day
        p15 = rec["p_total_w"][: steps // 15 * 15].reshape(-1, 15).mean(-1)
        days = steps // 1440
        peak = p15[: days * 96].reshape(days, 96).max(-1).mean() if days >= 1 else p15.max()
        acc["peak_w"] = peak
        return acc, rec

    return jax.jit(jax.vmap(one_house))


def summarize(acc: dict[str, Any], steps: int) -> dict[str, np.ndarray]:
    """Per-house KPIs normalised per day (docs/05 §2.1)."""
    days = steps / 1440.0
    a = {k: np.asarray(v) for k, v in acc.items()}
    out = {
        "E_kwh_day": a["energy_kwh"] / days,
        "Cost_day": a["cost"] / days,
        "Peak_w": a["peak_w"],
        "TDH_day": a["tdh"] / days,
        "VDH_day": a["vdh"] / days,
        "Override_day": a["overrides"] / days,
        "Switch_day": a["switches"] / days,
        "Shield_pct": 100.0 * a["shield"] / np.maximum(a["switches"] + a["shield"], 1.0),
        "Anticipation_pct": 100.0 * a["antic"] / np.maximum(a["arrivals"], 1.0),
        "Bytes_house_min": a["bytes"] / steps,
        "Active_pct": 100.0 * a["active_min"] / steps,
        "Failovers": a["failover"],
        "PresenceMAE": a["presence_mae"] / steps,
    }
    return out


def evaluate(policy: PolicyFn, params: EnvParams, steps: int, seed: int = 0, env: HomeSwarmEnv | None = None):
    n = np.asarray(params.zone_mask).shape[0]
    fn = make_eval(policy, steps, env)
    keys = jax.random.split(jax.random.PRNGKey(seed), n)
    acc, _ = fn(keys, jax.tree_util.tree_map(jnp.asarray, params))
    return summarize(acc, steps)
