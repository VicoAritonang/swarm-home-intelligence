"""ET4 — operational value of calibrated FDD vs reactive maintenance (docs/22 §4.4).

1. Paired simulations (same towers/seeds, smart-RBC operator): no faults vs the same towers with one fault
   type injected at full severity in K eligible public zones → daily impact per fault instance
   (Rp of energy + Rp-priced dissatisfaction/IAQ/visual, from the monetised objective).
2. Per-class detection rate and delay of the calibrated FDD on unseen test towers (ET3 output).
3. Value per fault instance = daily impact × (reactive delay − (FDD delay + technician response));
   undetected faults fall back to the reactive delay. False alarms cost a verification (remote check of the BMS
   trend, Rp 25k) or a site visit (Rp 100k).
4. The alarm operating point (τ, k) is chosen to maximise *net* value on half of the test towers and reported on
   the other half (no selection on the reporting set). Annualised for the reference tower with stated incidences.

    python scripts/tower/run_ops_value.py [--reuse-impact]

    python scripts/tower/run_ops_value.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from homeswarm.tower import building_gen as bg
from homeswarm.tower import runner
from homeswarm.tower import spec as S

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "reports" / "raw" / "tower"
L = S.LAMBDA
# assumptions (docs/22 §4.4) — days until a fault is noticed and fixed without FDD
REACTIVE_DAYS = {"filter_clog": 5.0, "refrigerant_leak": 5.0, "sensor_drift": 15.0, "damper_stuck": 15.0, "lamp_failure": 1.0}
RESPONSE_H = 8.0
FALSE_ALARM_RP = {"remote_check": 25_000.0, "site_visit": 100_000.0}
GRID = [(tau, k) for tau in (0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999) for k in (12, 24, 48, 96)]
# incidences per public zone per year (assumed; filter clogging dominates when cleaning is irregular)
INCIDENCE = {"filter_clog": 2.0, "refrigerant_leak": 0.2, "sensor_drift": 0.3, "damper_stuck": 0.2, "lamp_failure": 0.5}
K_ZONES = 6
DAYS = 3


def daily_rp(k):
    return (k["Cost_day"] + L["dissat_ph"] * k["Dissat_ph_day"] + L["iaq_ph"] * k["IAQ_ph_day"]
            + L["visual_ph"] * k["Visual_ph_day"])


def load_probs():
    z = np.load(ROOT / "data" / "processed" / "fdd_test_probs.npz")
    return z["probs"].astype(np.float32), z["Y"], z["zmask"]


def per_class_detection(probs, Y, zmask, tau, k):
    """Per fault class: detection rate & median delay; plus false-alarm onsets per normal zone-day."""
    B, T, P, _ = probs.shape
    alarm = (1.0 - np.nan_to_num(probs[..., 0], nan=1.0) > tau) & zmask[:, None, :]
    run = np.zeros(alarm.shape, np.int32)
    for t in range(1, T):
        run[:, t] = np.where(alarm[:, t], run[:, t - 1] + 1, 0)
    fired = run >= k
    out = {f: {"n": 0, "det": 0, "delays": []} for f in S.FAULTS[1:]}
    fa, normal_days = 0, 0.0
    for b in range(B):
        for p_ in range(P):
            lab = Y[b, :, p_]
            if not zmask[b, p_]:
                continue
            t_end = int(np.argmax(lab > 0)) if (lab > 0).any() else T
            fa += int((np.diff(fired[b, :t_end, p_].astype(int)) == 1).sum())
            normal_days += t_end * 5 / 1440
            if not (lab > 0).any():
                continue
            c = S.FAULTS[int(lab.max())]
            t0 = int(np.argmax(lab > 0))
            hits = np.nonzero(fired[b, t0:, p_])[0]
            out[c]["n"] += 1
            if len(hits):
                out[c]["det"] += 1
                out[c]["delays"].append(hits[0] * 5 / 60.0)
    det = {c: {"n": v["n"], "detection_rate": v["det"] / max(v["n"], 1),
               "delay_h_median": float(np.median(v["delays"])) if v["delays"] else None} for c, v in out.items()}
    return det, fa / max(normal_days, 1e-6)


def net_value(det, fa_rate, impact, n_pub, fa_rp):
    value, gross = {}, 0.0
    for c in S.FAULTS[1:]:
        d_rate = det[c]["detection_rate"]
        d_h = det[c]["delay_h_median"] or 0.0
        days_saved = max(REACTIVE_DAYS[c] - (d_h + RESPONSE_H) / 24.0, 0.0)
        per_inst = max(impact[c]["rp_per_fault_day_mean"], 0.0) * days_saved * d_rate
        per_year = per_inst * INCIDENCE[c] * n_pub
        value[c] = {**det[c], "reactive_days": REACTIVE_DAYS[c], "days_saved": days_saved, "rp_per_instance": per_inst,
                    "incidence_per_zone_year": INCIDENCE[c], "rp_per_year": per_year}
        gross += per_year
    fa_cost = fa_rate * n_pub * 365 * fa_rp
    return value, gross, fa_cost


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-impact", action="store_true")
    args = ap.parse_args()
    n_pub = int(np.asarray(bg.reference().zmask)[S.MAX_UNITS:].sum())
    if args.reuse_impact and (RAW / "et4_ops_value.json").exists():
        impact = json.loads((RAW / "et4_ops_value.json").read_text())["impact"]
    else:
        impact = simulate_impact()
    probs, Y, zmask = load_probs()
    half = probs.shape[0] // 2
    sel, rep = slice(0, half), slice(half, None)
    res = {"impact": impact, "public_zones": n_pub, "assumptions": {
        "reactive_days": REACTIVE_DAYS, "response_h": RESPONSE_H, "false_alarm_rp": FALSE_ALARM_RP, "incidence": INCIDENCE},
        "scenarios": {}}
    for scen, fa_rp in FALSE_ALARM_RP.items():
        best = None
        for tau, k in GRID:
            det, fa = per_class_detection(probs[sel], Y[sel], zmask[sel], tau, k)
            _, gross, fa_cost = net_value(det, fa, impact, n_pub, fa_rp)
            if best is None or gross - fa_cost > best[0]:
                best = (gross - fa_cost, tau, k)
        _, tau, k = best
        det, fa = per_class_detection(probs[rep], Y[rep], zmask[rep], tau, k)
        value, gross, fa_cost = net_value(det, fa, impact, n_pub, fa_rp)
        det_all = sum(v["detection_rate"] * v["n"] for v in det.values()) / max(sum(v["n"] for v in det.values()), 1)
        res["scenarios"][scen] = {"false_alarm_rp": fa_rp, "tau": tau, "k": k, "false_alarms_per_zone_day": fa,
                                  "detection_rate": det_all, "value": value, "gross_rp_per_year": gross,
                                  "false_alarm_rp_per_year": fa_cost, "net_rp_per_year": gross - fa_cost}
        print(scen, {kk: vv for kk, vv in res["scenarios"][scen].items() if kk != "value"}, flush=True)
    # the ET3 FA-target operating point, for reference
    z = np.load(ROOT / "data" / "processed" / "fdd_test_probs.npz")
    det, fa = per_class_detection(probs[rep], Y[rep], zmask[rep], float(z["tau"]), int(z["k"]))
    value, gross, fa_cost = net_value(det, fa, impact, n_pub, FALSE_ALARM_RP["site_visit"])
    res["et3_operating_point"] = {"tau": float(z["tau"]), "k": int(z["k"]), "false_alarms_per_zone_day": fa,
                                  "gross_rp_per_year": gross, "false_alarm_rp_per_year": fa_cost, "net_rp_per_year": gross - fa_cost}
    main_s = res["scenarios"]["remote_check"]
    res.update({"value": main_s["value"], "gross_rp_per_year": main_s["gross_rp_per_year"],
                "false_alarm_rp_per_year": main_s["false_alarm_rp_per_year"], "net_rp_per_year": main_s["net_rp_per_year"]})
    (RAW / "et4_ops_value.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("impact", "value", "scenarios")}, indent=1))


def simulate_impact() -> dict:
    n = 12
    steps = DAYS * S.STEPS_PER_DAY
    base = bg.batch("test_iid", n, days=DAYS, start=500, fault_rate=0.0)
    pol = runner.rbc_policy("smart_rbc")
    k0 = runner.evaluate(pol, base, steps, seed=3)
    rp0 = daily_rp(k0)
    rng = np.random.default_rng(0)
    impact = {}
    for fi, fname in enumerate(S.FAULTS[1:], start=1):
        ft = np.asarray(base.fault_type).copy()
        fs = np.asarray(base.fault_start).copy()
        fr = np.asarray(base.fault_ramp).copy()
        for b in range(n):
            elig = [z for z in range(S.MAX_UNITS, S.MAX_Z - 1) if base.zmask[b, z]
                    and (base.has_ac[b, z] or fname in ("sensor_drift", "lamp_failure"))
                    and not (fname == "damper_stuck" and base.ztype[b, z] == S.TZ["basement"])]
            for z in rng.choice(elig, size=min(K_ZONES, len(elig)), replace=False):
                ft[b, z], fs[b, z], fr[b, z] = fi, 0, 1
        pf = base._replace(fault_type=ft, fault_start=fs, fault_ramp=fr)
        kf = runner.evaluate(pol, pf, steps, seed=3)
        d = (daily_rp(kf) - rp0) / K_ZONES
        impact[fname] = {"rp_per_fault_day_mean": float(d.mean()), "rp_per_fault_day_ci": [float(np.quantile(d, 0.1)), float(np.quantile(d, 0.9))],
                         "energy_rp_per_fault_day": float(((kf["Cost_day"] - k0["Cost_day"]) / K_ZONES).mean()),
                         "dissat_ph_per_fault_day": float(((kf["Dissat_ph_day"] - k0["Dissat_ph_day"]) / K_ZONES).mean())}
        print(fname, impact[fname], flush=True)
    return impact

if __name__ == "__main__":
    main()
