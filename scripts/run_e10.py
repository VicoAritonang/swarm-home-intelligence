"""E10 — preference adaptation from overrides (docs/05 E10, scenario SC-09).

Reduced-order setting: the AC tracks whatever set-point the controller chooses (±0.5 °C
hysteresis, as in the simulator's thermostat), so the only thing that matters is how fast the
controller learns the occupant's hidden, context-dependent preference. The occupant uses the
*same* user model as HomeSwarm-Sim (docs/15 §5.3): per-minute override probability
σ(β·(excess − 1))·0.2 when outside the band, wish ≈ preference + N(0, 0.5²).

Variants: none (fixed prior), EMA (sim baseline in core.estimators), LinUCB, Thompson.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from homeswarm.agents.preference_bandit import BayesLinear, features
from homeswarm.core import estimators as est

ROOT = Path(__file__).resolve().parents[1]
DAYS = 14


def occupant(rng: np.random.Generator) -> dict:
    """SC-09: a newcomer with an extreme preference (likes it cold), different when sleeping."""
    return {"t_pref": rng.uniform(22.8, 23.5), "sleep_shift": rng.uniform(-0.8, 0.0), "band": rng.uniform(0.6, 0.9),
            "beta": rng.uniform(1.5, 4.0)}


def run(variant: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    occ = occupant(rng)
    model = BayesLinear(rng=np.random.default_rng(seed + 1))
    ema = est.PREF_PRIOR_C
    ov_per_day = np.zeros(DAYS)
    for day in range(DAYS):
        weekend = day % 7 >= 5
        t_out_day = 30 + rng.normal(0, 1)
        sp_cmd = None
        hold = 0
        for minute in range(17 * 60, 24 * 60 + 7 * 60):  # occupied 17:00 → 07:00
            hour = (minute / 60) % 24
            sleeping = hour >= 22.5 or hour < 6.5
            phi = features(hour, sleeping, t_out_day, weekend)
            if hold > 0:
                hold -= 1
            elif minute % 30 == 0 or sp_cmd is None:  # agent re-decides every 30 min
                if variant == "none":
                    target = est.PREF_PRIOR_C
                elif variant == "ema":
                    target = ema
                else:
                    target = model.decide(phi, variant)
                sp_cmd = float(np.clip(np.round(target), 22, 28))
            temp = sp_cmd + rng.uniform(-0.5, 0.5)
            pref = occ["t_pref"] + (occ["sleep_shift"] if sleeping else 0.0)
            excess = max(abs(temp - pref) - occ["band"], 0.0)
            p_ov = 1 / (1 + np.exp(-occ["beta"] * (excess - 1.0))) * 0.2 * (excess > 0)
            if rng.random() < p_ov:
                wish = float(np.clip(np.round(pref + rng.normal(0, 0.5)), 22, 28))
                ov_per_day[day] += 1
                sp_cmd = wish
                hold = 30  # shield: override wins for hold_time
                ema = float(est.pref_update(np, np.float64(ema), np.float64(wish), np.bool_(True)))
                if variant in ("linucb", "thompson", "mean"):
                    model.update(phi, wish)
    return ov_per_day


def main() -> None:
    out = ROOT / "reports" / "raw" / "e10"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for v in ("none", "ema", "linucb", "thompson"):
        curves = np.stack([run(v, s) for s in range(100, 120)])
        week1, week2 = curves[:, :7].mean(), curves[:, 7:].mean()
        res[v] = {"override_per_day_mean": curves.mean(0).round(3).tolist(), "week1": round(float(week1), 3),
                  "week2": round(float(week2), 3),
                  "reduction_week2_vs_week1_pct": round(100 * (1 - week2 / max(week1, 1e-9)), 1),
                  "reduction_vs_none_week2_pct": None}
        print(v, res[v]["week1"], res[v]["week2"], res[v]["reduction_week2_vs_week1_pct"])
    for v in res:
        res[v]["reduction_vs_none_week2_pct"] = round(100 * (1 - res[v]["week2"] / res["none"]["week2"]), 1)
    (out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
