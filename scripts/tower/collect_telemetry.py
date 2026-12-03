"""Collect BMS telemetry from TowerSwarm-Sim for the supervised models (docs/22 §T2–T3).

Runs a mix of the two rule-based operators on generated towers with an elevated fault rate and stores,
for every public zone and 5-minute step, what a real BMS would log (sensed values + commands + meter
readings) together with ground-truth fault labels. Output: data/processed/tower_telemetry_<split>.npz

    python scripts/tower/collect_telemetry.py --split train --buildings 32 --days 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.tower import building_gen as bg
from homeswarm.tower import rbc
from homeswarm.tower import spec as S
from homeswarm.tower.env import TowerEnv, time_features

ROOT = Path(__file__).resolve().parents[2]
PUB = slice(S.MAX_UNITS, S.MAX_Z - 1)
# per-step features of one public zone (what the BMS logs)
FEATURES = ("t_sens", "ac_sp", "ac_on", "ac_kw_per_kwcap", "light_mode", "lamp_kw_per_kw", "lvl_cmd", "lux_rel",
            "vent", "co2", "people_est", "t_out", "ghi")


def make_collect(env: TowerEnv, steps: int):
    def one(p, key, which):
        k0, k1 = jax.random.split(key)
        obs, st = env.reset(k0, p)

        def body(carry, _):
            obs, st, k = carry
            k, ke = jax.random.split(k)
            tf = time_features(p, st.t)
            a = jax.lax.cond(which == 0, lambda: rbc.bms_schedule(p, st, tf), lambda: rbc.smart_rbc(p, st, tf))
            obs2, st2, _, _, info = env.step(ke, st, a, p)
            cap_kw = jnp.maximum(p.ac_cap_w / 1000.0, 1e-3)
            feat = jnp.stack([
                info["z_t_sens"], info["z_ac_sp"] * info["z_ac_on"], info["z_ac_on"].astype(jnp.float32),
                info["z_ac_kw"] / cap_kw, info["z_light"].astype(jnp.float32),
                info["z_lamp_kw"] / jnp.maximum(p.lamp_w / 1000.0, 1e-3), info["z_lvl_cmd"],
                info["z_lux"] / jnp.maximum(p.lux_full, 1.0), info["z_vent"].astype(jnp.float32), info["z_co2"],
                info["z_people_est"], jnp.full(S.MAX_Z, info["t_out"]), jnp.full(S.MAX_Z, info["ghi"]),
            ], -1)[PUB]
            return (obs2, st2, k), (feat.astype(jnp.float16), info["fault_label"][PUB].astype(jnp.int8),
                                   info["z_people"][PUB].astype(jnp.float16))

        _, out = jax.lax.scan(body, (obs, st, k1), None, steps)
        return out

    return jax.jit(jax.vmap(one))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--buildings", type=int, default=32)
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--fault-rate", type=float, default=0.12)
    ap.add_argument("--chunk", type=int, default=8)
    args = ap.parse_args()
    env = TowerEnv()
    steps = args.days * S.STEPS_PER_DAY
    fn = make_collect(env, steps)
    X, Y, P, meta = [], [], [], {"ztype": [], "zmask": [], "has_ac": [], "event_start": [], "event_end": [],
                                "event_n": [], "start_dow": []}
    start = 50_000 if args.split == "train" else 0
    for i in range(0, args.buildings, args.chunk):
        n = min(args.chunk, args.buildings - i)
        p = bg.batch(args.split, n, days=args.days, start=start + i, fault_rate=args.fault_rate)
        which = jnp.asarray(np.arange(n) % 2)
        x, y, pe = jax.device_get(fn(jax.tree_util.tree_map(jnp.asarray, p), jax.random.split(jax.random.PRNGKey(i), n), which))
        X.append(x)
        Y.append(y)
        P.append(pe)
        for k in ("ztype", "zmask", "has_ac"):
            meta[k].append(np.asarray(getattr(p, k))[:, PUB])
        for k in ("event_start", "event_end", "event_n", "start_dow"):
            meta[k].append(np.asarray(getattr(p, k)))
        print(f"collected {i + n}/{args.buildings}", flush=True)
    out = ROOT / "data" / "processed" / f"tower_telemetry_{args.split}.npz"
    np.savez_compressed(out, X=np.concatenate(X), Y=np.concatenate(Y), people=np.concatenate(P),
                        features=np.array(FEATURES), **{k: np.concatenate(v) for k, v in meta.items()})
    y = np.concatenate(Y)
    print("saved", out, "X", np.concatenate(X).shape, "label counts", np.bincount(y.ravel().astype(int), minlength=S.N_FAULTS))


if __name__ == "__main__":
    main()
