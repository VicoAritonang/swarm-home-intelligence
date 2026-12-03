"""ET8 — sensitivity of the conclusions to the assumptions (docs/22 §5, §7).

A) Scenario sensitivity (re-simulated, same unseen towers): tariff WBP multiplier K, demand-flex opt-in
   share, rooftop PV size, a +2 °C heat wave, and towers whose corridors are naturally ventilated.
B) Price sensitivity (evaluation-time re-weighting, no re-simulation): the monetised objective with the
   priced comfort / override / IAQ terms halved or doubled — does the ranking learned-vs-rule survive?

    python scripts/tower/run_sensitivity.py [--ckpts ...]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from homeswarm.eval import metrics
from homeswarm.tower import building_gen as bg
from homeswarm.tower import policies, runner
from homeswarm.tower import spec as S

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("rev", ROOT / "scripts" / "tower" / "run_eval.py")
rev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rev)


def scenarios(base):
    rng = np.random.default_rng(0)
    units = np.asarray(base.zmask)[:, : S.MAX_UNITS]

    def opt_in(frac):
        opt = units & (rng.random(units.shape) < frac)
        am = np.asarray(base.amask).copy()
        am[:, : S.MAX_UNITS] = opt
        return {"opt_in": opt, "amask": am, "has_unit_sensor": np.asarray(base.has_unit_sensor) | opt}

    w = np.asarray(base.weather).copy()
    w[..., 0] += 2.0
    corr = np.asarray(base.ztype) == S.TZ["corridor"]
    return {
        "nominal": {},
        "K=1.4": {"k_wbp": 1.4}, "K=2.0": {"k_wbp": 2.0},
        "opt-in 20%": opt_in(0.2), "opt-in 70%": opt_in(0.7),
        "PV 0": {"pv_kwp": 0.0}, "PV ×3": {"pv_kwp": np.asarray(base.pv_kwp) * 3},
        "gelombang panas +2°C": {"weather": w},
        "koridor tanpa AC": {"has_ac": np.asarray(base.has_ac) & ~corr},
    }


def apply(base, ov):
    if not ov:
        return base
    plain = {k: v for k, v in ov.items() if np.ndim(v) == 0}
    arrays = {k: np.asarray(v, dtype=np.asarray(getattr(base, k)).dtype) for k, v in ov.items() if np.ndim(v) > 0}
    p = bg.replace(base, **plain) if plain else base
    return p._replace(**arrays) if arrays else p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=None)
    ap.add_argument("--buildings", type=int, default=12)
    ap.add_argument("--days", type=int, default=3)
    args = ap.parse_args()
    ckpts = args.ckpts or list(policies.best_per_variant(ROOT).values())
    pols = [("smart_rbc", runner.rbc_policy("smart_rbc")), ("bms_schedule", runner.rbc_policy("bms_schedule"))]
    pols += [policies.load(f"ckpt:{ROOT / c}") for c in ckpts]
    base = bg.batch("test_iid", args.buildings, days=args.days, start=1300)
    steps = args.days * S.STEPS_PER_DAY
    out: dict = {"buildings": args.buildings, "days": args.days, "scenarios": {}, "prices": {}}
    nominal: dict = {}
    for sc, ov in scenarios(base).items():
        p = apply(base, ov)
        ks = {name: runner.evaluate(pol, p, steps, seed=11) for name, pol in pols}
        ref = rev.monetised(ks["smart_rbc"])["total"]
        out["scenarios"][sc] = {}
        for name, k in ks.items():
            tot = rev.monetised(k)["total"]
            out["scenarios"][sc][name] = {"monetised_rel_rbc": metrics.bootstrap_ci(tot / ref),
                                          "cost_day": float(np.mean(k["Cost_day"])),
                                          "dissat_pct": float(np.mean(k["Dissat_pct"])), "peak_kw": float(np.mean(k["Peak_kw"]))}
        print(sc, {n: round(v["monetised_rel_rbc"][0], 3) for n, v in out["scenarios"][sc].items()}, flush=True)
        if sc == "nominal":
            nominal = ks
    for term, mults in (("dissat_ph", (0.5, 2.0)), ("override", (0.25, 4.0)), ("iaq_ph", (0.5, 2.0)), ("wait_ph", (0.5, 2.0))):
        for m in mults:
            saved = S.LAMBDA[term]
            S.LAMBDA[term] = saved * m
            try:
                ref = rev.monetised(nominal["smart_rbc"])["total"]
                out["prices"][f"{term} ×{m}"] = {n: metrics.bootstrap_ci(rev.monetised(k)["total"] / ref) for n, k in nominal.items()}
            finally:
                S.LAMBDA[term] = saved
    (ROOT / "reports" / "raw" / "tower" / "et8_sensitivity.json").write_text(json.dumps(out, indent=1))
    print("prices", {k: {n: round(v[0], 3) for n, v in d.items()} for k, d in out["prices"].items()})


if __name__ == "__main__":
    main()
