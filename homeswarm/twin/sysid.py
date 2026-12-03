"""M5 thermal digital twin — gray-box 2R2C system identification (docs/04 §6, docs/11 M5).

Fits per-zone parameters from *observable* logs only (zone temperature sensor, outdoor
temperature, GHI, AC electrical power from the plug, presence), by multi-step simulation
error (not one-step), as docs/11 prescribes. Unmodelled couplings (neighbours, appliances)
are absorbed by a constant gain and, if RMSE stays > 0.5 °C, a small residual model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

DT = 60.0
PARAMS = ("log_ca", "log_cm", "log_ua_am", "log_ua_ao", "k_sol", "q0", "cop_eff", "q_person")


@dataclass
class Logs:
    t_meas: np.ndarray  # °C, zone sensor
    t_out: np.ndarray
    ghi: np.ndarray
    p_ac_w: np.ndarray  # electrical power of the zone's AC (plug / CT)
    presence: np.ndarray  # p(presence)


def simulate(theta: np.ndarray, lg: Logs, t0: float, tm0: float) -> np.ndarray:
    ca, cm, ua_am, ua_ao = np.exp(theta[:4])
    k_sol, q0, cop, qp = theta[4:]
    n = len(lg.t_out)
    ta, tm = t0, tm0
    out = np.empty(n)
    for i in range(n):
        q = (ua_am * (tm - ta) + ua_ao * (lg.t_out[i] - ta) + k_sol * lg.ghi[i] + q0 + qp * lg.presence[i]
             - cop * lg.p_ac_w[i])
        for _ in range(6):  # 10 s sub-steps, like the simulator
            ta_new = ta + 10.0 * q / ca
            tm = tm + 10.0 * ua_am * (ta - tm) / cm
            ta = ta_new
            q = (ua_am * (tm - ta) + ua_ao * (lg.t_out[i] - ta) + k_sol * lg.ghi[i] + q0 + qp * lg.presence[i]
                 - cop * lg.p_ac_w[i])
        out[i] = ta
    return out


def _windows(n: int, horizon: int, stride: int) -> list[tuple[int, int]]:
    return [(s, s + horizon) for s in range(0, n - horizon, stride)]


def fit(lg: Logs, horizon_min: int = 360, stride_min: int = 180) -> tuple[np.ndarray, dict]:
    """Multi-step least squares over overlapping 6 h windows (state re-initialised from the sensor)."""
    wins = _windows(len(lg.t_out), horizon_min, stride_min)

    def resid(theta: np.ndarray) -> np.ndarray:
        r = []
        for s, e in wins:
            sub = Logs(*(a[s:e] for a in (lg.t_meas, lg.t_out, lg.ghi, lg.p_ac_w, lg.presence)))
            pred = simulate(theta, sub, lg.t_meas[s], lg.t_meas[s])
            r.append(pred - sub.t_meas)
        return np.concatenate(r)

    x0 = np.array([np.log(2e5), np.log(5e6), np.log(300.0), np.log(80.0), 0.5, 50.0, 2.5, 80.0])
    lo = np.array([np.log(2e4), np.log(3e5), np.log(20.0), np.log(10.0), 0.0, -200.0, 1.0, 0.0])
    hi = np.array([np.log(2e6), np.log(5e7), np.log(3000.0), np.log(1000.0), 5.0, 500.0, 5.0, 300.0])
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=200)
    return sol.x, {"cost": float(sol.cost), "nfev": int(sol.nfev), "success": bool(sol.success)}


def rmse_ahead(theta: np.ndarray, lg: Logs, horizon_min: int) -> float:
    errs = []
    for s, e in _windows(len(lg.t_out), horizon_min, max(30, horizon_min // 2)):
        sub = Logs(*(a[s:e] for a in (lg.t_meas, lg.t_out, lg.ghi, lg.p_ac_w, lg.presence)))
        pred = simulate(theta, sub, lg.t_meas[s], lg.t_meas[s])
        errs.append(pred[-1] - sub.t_meas[-1])
    return float(np.sqrt(np.mean(np.square(errs))))
