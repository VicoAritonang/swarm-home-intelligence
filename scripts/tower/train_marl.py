"""Train a TowerSwarm learner (experiment ET2, docs/22 §6, docs/24).

    python scripts/tower/train_marl.py --variant mfmappo --seed 0 --steps 40000000
    python scripts/tower/train_marl.py --variant hive_dec --seed 1 --steps 40e6

Variants: mfmappo / ippo (flat shared policy, CTDE), hive (species heads + learned messages, shared
parameters), hive_dec (swarm learning: per-peer parameters + gossip + role federation), hive_dec_nomsg,
hive_dec_isolated (ablations).

Validation during training: greedy policy on unseen val towers vs smart_rbc on the same towers/seeds;
the checkpoint with the best validation return is kept as ``best.npz``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from homeswarm.tower import building_gen as bg
from homeswarm.tower import hive_train, marl, runner
from homeswarm.tower import spec as S

ROOT = Path(__file__).resolve().parents[2]


def make_val_eval(n: int, days: int):
    params = bg.batch("val", n, days=days)
    steps = days * S.STEPS_PER_DAY
    ref = runner.evaluate(runner.rbc_policy("smart_rbc"), params, steps, seed=0)

    def eval_fn(policy):
        k = runner.evaluate(policy, params, steps, seed=0)
        ts = runner.towerscore(k, ref)
        return {"val_return_day": float(np.mean(k["Return_day"])), "val_ref_return_day": float(np.mean(ref["Return_day"])),
                "val_towerscore": float(np.mean(ts["TowerScore"])), "val_cost_day": float(np.mean(k["Cost_day"])),
                "val_dissat_ph_day": float(np.mean(k["Dissat_ph_day"])), "val_peak_kw": float(np.mean(k["Peak_kw"])),
                "val_ref_cost_day": float(np.mean(ref["Cost_day"]))}

    return eval_fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mfmappo", choices=["mfmappo", "ippo", *hive_train.VARIANTS])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=float, default=40e6)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--rollout", type=int, default=96)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.variant in hive_train.VARIANTS:
        cfg = hive_train.HiveConfig(variant=args.variant, seed=args.seed, total_agent_steps=int(args.steps),
                                    n_envs=args.n_envs, rollout=args.rollout, lr=args.lr, eval_every=args.eval_every,
                                    **hive_train.VARIANTS[args.variant])
        trainer = hive_train.train
    else:
        cfg = marl.TowerPPOConfig(variant=args.variant, seed=args.seed, total_agent_steps=int(args.steps),
                                  n_envs=args.n_envs, rollout=args.rollout, lr=args.lr, eval_every=args.eval_every)
        trainer = marl.train
    out = ROOT / "reports" / "raw" / "tower" / "train" / f"{args.variant}{args.tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log_f = (out / "log.jsonl").open("w")

    def log(line: str) -> None:
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(json.dumps({"backend": jax.default_backend(), "config": {k: str(v) for k, v in vars(args).items()}}))
    res = trainer(cfg, out, log=log, eval_fn=make_val_eval(cfg.eval_buildings, cfg.eval_days))
    log(json.dumps({"best_update": res["best_update"]}))


if __name__ == "__main__":
    main()
