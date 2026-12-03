"""Throughput benchmark of HomeSwarm-Sim L1 (docs/04 §5, docs/15 §12)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp

from homeswarm.agents import rbc
from homeswarm.sim import house_gen
from homeswarm.sim.env import HomeSwarmEnv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--houses", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--steps", type=int, default=256)
    args = ap.parse_args()
    env = HomeSwarmEnv()
    results = []
    for n in args.houses:
        params, metas = house_gen.batch("train", n, days=2)
        n_agents = sum(len(m.zone_ids) for m in metas)
        pj = jax.tree_util.tree_map(jnp.asarray, params)

        @jax.jit
        def run(keys, p):
            obs, st = jax.vmap(env.reset)(keys, p)

            def body(c, k):
                obs, st = c
                a = rbc.rbc_ha(jnp, obs.obs)
                obs, st, r, d, info = jax.vmap(env.step)(jax.random.split(k, n), st, a, p)
                return (obs, st), r.sum()

            _, rs = jax.lax.scan(body, (obs, st), jax.random.split(keys[0], args.steps))
            return rs.sum()

        keys = jax.random.split(jax.random.PRNGKey(0), n)
        run(keys, pj).block_until_ready()
        t0 = time.perf_counter()
        run(keys, pj).block_until_ready()
        dt = time.perf_counter() - t0
        row = {"houses": n, "steps": args.steps, "house_steps_per_s": round(n * args.steps / dt),
               "agent_steps_per_s": round(n_agents * args.steps / dt), "backend": jax.default_backend()}
        print(json.dumps(row))
        results.append(row)
    out = Path(__file__).resolve().parents[1] / "reports" / "raw" / "bench.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
