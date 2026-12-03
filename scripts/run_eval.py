"""Evaluate policies on a split and write per-house KPIs + HomeScore (docs/16 §2, §14).

    python scripts/run_eval.py --eid e0 --policies rbc_ha rbc_sched random noop
    python scripts/run_eval.py --eid e1 --policies rbc_ha ckpt:reports/raw/train/mappo_s0/checkpoint.npz
    python scripts/run_eval.py --eid e8 --scenario sc05 --arch 0 1 2 --policies ckpt:...
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.agents import rbc
from homeswarm.agents.mappo import greedy_policy_fn, load_checkpoint, train_w_of
from homeswarm.eval import metrics, runner
from homeswarm.sim import house_gen, scenarios

ROOT = Path(__file__).resolve().parents[1]


def get_policy(name: str):
    if name == "rbc_ha":
        return lambda k, o: rbc.rbc_ha(jnp, o.obs)
    if name == "rbc_sched":
        return lambda k, o: rbc.rbc_sched(jnp, o.obs)
    if name == "random":
        return lambda k, o: rbc.random_policy(k, o.mask)
    if name == "noop":
        return lambda k, o: rbc.noop_policy(jnp, o.obs)
    if name.startswith("ckpt:"):
        meta, params, norms = load_checkpoint(ROOT / name[5:])
        return greedy_policy_fn(meta["config"]["variant"], params, norms, train_w_of(meta))
    raise ValueError(name)


def label(name: str) -> str:
    if name.startswith("ckpt:"):
        return Path(name[5:]).parent.name
    return name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eid", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--split", default="test_iid")
    ap.add_argument("--houses", type=int, default=100)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--scenario", default=None, help="sc01..sc12 (real_home_v1 preset)")
    ap.add_argument("--set", nargs="*", default=[], help="param overrides k=v (e.g. map_mode=0 p_loss=0.3)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = ROOT / "reports" / "raw" / args.eid
    out.mkdir(parents=True, exist_ok=True)
    if args.scenario:
        params, metas, days = scenarios.build(args.scenario, n=args.houses, seed=args.seed)
    else:
        params, metas = house_gen.batch(args.split, args.houses, days=args.days)
        days = args.days
    overrides = {}
    for kv in args.set:
        k, v = kv.split("=")
        overrides[k] = json.loads(v)
    if overrides:
        params = house_gen.replace(params, **overrides)
    steps = days * 1440
    results = {}
    for name in args.policies:
        t0 = time.time()
        kpi = runner.evaluate(get_policy(name), params, steps, seed=args.seed)
        results[label(name)] = kpi
        print(f"{label(name):>24s}  {time.time() - t0:6.1f}s  " +
              "  ".join(f"{k}={np.mean(v):.3f}" for k, v in kpi.items()), flush=True)
    base = results.get("rbc_ha")
    summary = {}
    tag = f"_{args.tag}" if args.tag else ""
    for name, kpi in results.items():
        row = {k: {"mean": float(np.mean(v)), "iqm": metrics.iqm(v)} for k, v in kpi.items()}
        if base is not None:
            hs = metrics.homescore(kpi, base)
            m, lo, hi = metrics.bootstrap_ci(hs["HomeScore"])
            row["HomeScore"] = {"iqm": m, "ci95": [lo, hi], **{k: float(np.mean(v)) for k, v in hs.items()}}
            kpi = {**kpi, "HomeScore": hs["HomeScore"]}
        summary[name] = row
        with (out / f"{name}{tag}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            keys = list(kpi)
            w.writerow(["house", "template", "zones", *keys])
            for i, m in enumerate(metas):
                w.writerow([m.name, m.template, len(m.zone_ids), *[float(np.asarray(kpi[k])[i]) for k in keys]])
    meta = {"eid": args.eid, "split": args.split, "houses": args.houses, "days": days, "seed": args.seed,
            "scenario": args.scenario, "overrides": overrides, "jax_backend": jax.default_backend()}
    (out / f"summary{tag}.json").write_text(json.dumps({"meta": meta, "results": summary}, indent=1))
    print(json.dumps({k: v.get("HomeScore", {}).get("iqm") for k, v in summary.items()}))


if __name__ == "__main__":
    main()
