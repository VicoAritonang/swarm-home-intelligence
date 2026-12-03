"""Evaluate TowerSwarm policies on a split (ET0 baselines / ET2 learners), docs/22 §5.

    python scripts/tower/run_eval.py --eid et0 --policies bms_schedule smart_rbc noop
    python scripts/tower/run_eval.py --eid et2 --all-ckpts --consensus      # every finished run, all seeds
    python scripts/tower/run_eval.py --eid et2 --policies smart_rbc ckpt:reports/raw/tower/train/hive_dec_s0/best.npz

Writes reports/raw/tower/<eid>/<policy>.csv (per building) and summary.json with
* per run: IQM + bootstrap CI of the monetised total relative to the reference, TowerScore, mean KPIs;
* per variant (seeds pooled): stratified bootstrap over (seed, building) — the multi-seed headline numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from homeswarm.eval import metrics
from homeswarm.tower import building_gen as bg
from homeswarm.tower import policies, runner
from homeswarm.tower import spec as S

ROOT = Path(__file__).resolve().parents[2]
L = S.LAMBDA


def monetised(k: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Rp-equivalent per day: energy bill + priced service-quality losses (the RL objective, all agents)."""
    parts = {
        "energy": k["Cost_day"],
        "comfort": L["dissat_ph"] * k["Dissat_ph_day"],
        "iaq": L["iaq_ph"] * k["IAQ_ph_day"],
        "visual": L["visual_ph"] * k["Visual_ph_day"],
        "override": L["override"] * k["Override_day"],
        "wait": L["wait_ph"] * k["Wait_ph_day"],
        "ev": L["ev_kwh"] * k["EV_unmet_kwh_day"],
        "pool": L["pool_h"] * k["Pool_missing_h_day"],
        "tank": L["tank"] * k["Tank_low_h_day"] * 12,
        "peak": L["peak_kw"] * k["Over_kwh_day"] * 12,
        "switch": L["switch"] * k["Switch_day"],
    }
    parts["total"] = sum(parts.values())
    return parts


def load_policy(spec: str, mode: str = "deploy"):
    return policies.load(spec, mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eid", default="et0")
    ap.add_argument("--policies", nargs="*", default=["bms_schedule", "smart_rbc", "noop"])
    ap.add_argument("--all-ckpts", action="store_true", help="add every finished training run (best.npz)")
    ap.add_argument("--consensus", action="store_true", help="also evaluate the swarm-mean of decentralised runs")
    ap.add_argument("--ref", default="smart_rbc")
    ap.add_argument("--split", default="test_iid")
    ap.add_argument("--buildings", type=int, default=32)
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / "reports" / "raw" / "tower" / args.eid
    out.mkdir(parents=True, exist_ok=True)
    params = bg.batch(args.split, args.buildings, days=args.days)
    steps = args.days * S.STEPS_PER_DAY
    specs: list[tuple[str, str]] = [(sp, "deploy") for sp in args.policies]
    if args.all_ckpts:
        for ck in policies.find_checkpoints(ROOT):
            specs.append((f"ckpt:{ck}", "deploy"))
            if args.consensus and policies.kind_of(ck) == "hive" and "dec" in ck.parent.name:
                specs.append((f"ckpt:{ck}", "consensus"))
    if args.ref not in [s for s, _ in specs]:
        specs.insert(0, (args.ref, "deploy"))
    res: dict[str, dict[str, np.ndarray]] = {}
    for sp, mode in specs:
        name, pol = load_policy(sp, mode)
        k = runner.evaluate(pol, params, steps, seed=args.seed)
        k.update({f"M_{m}": v for m, v in monetised(k).items()})
        res[name] = k
        with (out / f"{name}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["building", *k.keys()])
            for i in range(args.buildings):
                w.writerow([i, *(float(v[i]) for v in k.values())])
        print(name, {m: round(float(np.mean(v)), 1) for m, v in k.items() if m in ("M_total", "Cost_day", "Dissat_ph_day", "Peak_kw")},
              flush=True)
    ref = res[args.ref]
    summary = {"split": args.split, "buildings": args.buildings, "days": args.days, "ref": args.ref, "policies": {},
               "variants": {}}
    for name, k in res.items():
        ts = runner.towerscore(k, ref)
        rel = k["M_total"] / ref["M_total"]
        summary["policies"][name] = {
            "towerscore_iqm_ci": metrics.bootstrap_ci(ts["TowerScore"]),
            "monetised_rel_iqm_ci": metrics.bootstrap_ci(rel),
            "p_better_than_ref_monetised": float(np.mean(rel < 1.0)),
            "kpi_mean": {m: float(np.mean(v)) for m, v in k.items()},
        }
    # seeds pooled per variant (stratified bootstrap over runs × buildings)
    groups: dict[str, list[str]] = {}
    for name in res:
        v, _ = policies.variant_seed(name.removesuffix("_consensus"))
        v = v + ("_consensus" if name.endswith("_consensus") else "")
        groups.setdefault(v, []).append(name)
    for v, names in groups.items():
        rel = np.stack([res[n]["M_total"] / ref["M_total"] for n in names])
        ts = np.stack([runner.towerscore(res[n], ref)["TowerScore"] for n in names])
        summary["variants"][v] = {
            "runs": names, "n_seeds": len(names),
            "monetised_rel_iqm_ci": metrics.bootstrap_ci(rel), "towerscore_iqm_ci": metrics.bootstrap_ci(ts),
            "p_better_than_ref_monetised": float(np.mean(rel < 1.0)),
            "seed_spread": [float(metrics.iqm(r)) for r in rel],
            "kpi_mean": {m: float(np.mean([np.mean(res[n][m]) for n in names])) for m in res[names[0]]},
        }
    if len([v for v in summary["variants"] if v not in ("bms_schedule", "smart_rbc", "noop")]) >= 2:
        learners = [v for v in summary["variants"] if v not in ("bms_schedule", "smart_rbc", "noop")]
        pi = {}
        for a in learners:
            for b in learners:
                if a < b:
                    xa = np.concatenate([res[n]["M_total"] for n in summary["variants"][a]["runs"]])
                    xb = np.concatenate([res[n]["M_total"] for n in summary["variants"][b]["runs"]])
                    pi[f"{a}<{b}"] = metrics.prob_improvement(xa, xb)
        summary["prob_improvement"] = pi
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({n: {"M_rel": v["monetised_rel_iqm_ci"], "seeds": v["n_seeds"]} for n, v in summary["variants"].items()},
                     indent=1))


if __name__ == "__main__":
    main()
