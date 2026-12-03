"""ET6 robustness + ET7 lever attribution for the learned tower policy (docs/22 §6).

ET6: the same unseen test towers under (a) nominal, (b) one floor-group edge peer down for a whole day
     (its agents fall back to the local smart-RBC reflex), (c) the core peer (lobby/basement/plant) down,
     (d) 30 % loss on the Building Field Map gossip.
ET7: hybrid policies — MF-MAPPO only for one agent group, smart-RBC for the rest — to attribute savings to
     public zones, demand-flex units and the plant agent.

    python scripts/tower/run_robustness.py                      # best seed of every variant (from ET2)
    python scripts/tower/run_robustness.py --ckpts reports/raw/tower/train/hive_dec_s0/best.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from homeswarm.eval import metrics
from homeswarm.tower import building_gen as bg
from homeswarm.tower import policies, rbc, runner
from homeswarm.tower import spec as S
from homeswarm.tower.env import time_features

ROOT = Path(__file__).resolve().parents[2]
sys_path = ROOT / "scripts" / "tower"


def monetised_total(k):
    import sys

    sys.path.insert(0, str(sys_path))
    from run_eval import monetised  # noqa: E402

    return monetised(k)["total"]


def hybrid(learned, groups: set[str]):
    zr = jnp.arange(S.MAX_Z)
    is_unit = zr < S.MAX_UNITS
    is_plant = zr == S.BUILDING_SLOT
    sel = jnp.zeros(S.MAX_Z, bool)
    if "public" in groups:
        sel = sel | (~is_unit & ~is_plant)
    if "units" in groups:
        sel = sel | is_unit
    if "plant" in groups:
        sel = sel | is_plant

    def f(key, obs, st, p):
        a_l = learned(key, obs, st, p)
        a_r = rbc.smart_rbc(p, st, time_features(p, st.t))
        return jnp.where(sel[:, None], a_l, a_r)

    return f


def default_ckpts() -> list[str]:
    """Best seed of every learned variant according to ET2 (or the first run of each variant)."""
    return list(policies.best_per_variant(ROOT).values())


def evaluate_ckpt(ckpt: str, base, steps, ref_tot) -> dict:
    name, learned = policies.load(f"ckpt:{ROOT / ckpt}")
    res: dict = {"ckpt": ckpt, "name": name}
    scen = {
        "nominal": {},
        "floor_peer_down_1d": {"crash_peer": 3, "crash_sched": [S.STEPS_PER_DAY, 2 * S.STEPS_PER_DAY]},
        "podium_peer_down_1d": {"crash_peer": 1, "crash_sched": [S.STEPS_PER_DAY, 2 * S.STEPS_PER_DAY]},
        "core_peer_down_1d": {"crash_peer": 0, "crash_sched": [S.STEPS_PER_DAY, 2 * S.STEPS_PER_DAY]},
        "map_loss_30pct": {"p_loss": 0.3},
        "map_loss_60pct": {"p_loss": 0.6},
    }
    res["et6"] = {}
    nominal = None
    for sname, ov in scen.items():
        p = bg.replace(base, **ov) if ov else base
        k = runner.evaluate(learned, p, steps, seed=7)
        tot = monetised_total(k)
        nominal = tot if nominal is None else nominal
        res["et6"][sname] = {"monetised_rel_ref": metrics.bootstrap_ci(tot / ref_tot),
                             "degradation_vs_nominal_pct": float(100 * (np.mean(tot) / np.mean(nominal) - 1)),
                             "cost_day": float(np.mean(k["Cost_day"])), "dissat_ph_day": float(np.mean(k["Dissat_ph_day"]))}
        print("ET6", name, sname, res["et6"][sname], flush=True)
    res["et7"] = {}
    for groups in (("public",), ("units",), ("plant",), ("public", "units", "plant")):
        k = runner.evaluate(hybrid(learned, set(groups)), base, steps, seed=7)
        tot = monetised_total(k)
        res["et7"]["+".join(groups)] = {
            "monetised_rel_ref": metrics.bootstrap_ci(tot / ref_tot),
            "saving_rp_day_vs_ref": float(np.mean(ref_tot - tot)),
            "cost_day": float(np.mean(k["Cost_day"])), "dissat_ph_day": float(np.mean(k["Dissat_ph_day"])),
            "peak_kw": float(np.mean(k["Peak_kw"]))}
        print("ET7", name, groups, res["et7"]["+".join(groups)], flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=None, help="default: best seed of every variant in ET2")
    ap.add_argument("--buildings", type=int, default=16)
    ap.add_argument("--days", type=int, default=3)
    args = ap.parse_args()
    ckpts = args.ckpts or default_ckpts()
    steps = args.days * S.STEPS_PER_DAY
    base = bg.batch("test_iid", args.buildings, days=args.days, start=900)
    ref = runner.evaluate(runner.rbc_policy("smart_rbc"), base, steps, seed=7)
    ref_tot = monetised_total(ref)
    runs = [evaluate_ckpt(c, base, steps, ref_tot) for c in ckpts]
    out = {"buildings": args.buildings, "days": args.days, "runs": runs}
    if runs:  # first run also at top level (report/lab backwards compatibility)
        out.update({"ckpt": runs[0]["ckpt"], "et6": runs[0]["et6"], "et7": runs[0]["et7"]})
    (ROOT / "reports" / "raw" / "tower" / "et6_et7.json").write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
