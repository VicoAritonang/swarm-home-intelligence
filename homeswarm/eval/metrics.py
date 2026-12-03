"""HomeScore (docs/16 §2, ADR-009) and robust aggregate statistics (IQM + stratified bootstrap,
probability of improvement — rliable-style, implemented here to keep dependencies small)."""

from __future__ import annotations

import numpy as np
from scipy import stats

HOMESCORE_KPIS = ("Cost_day", "E_kwh_day", "Peak_w", "TDH_day", "VDH_day", "Override_day")
DELTA = {"TDH_day": 0.1, "VDH_day": 0.1, "Override_day": 0.1, "Cost_day": 1.0, "E_kwh_day": 0.01, "Peak_w": 1.0}


def homescore(kpi: dict[str, np.ndarray], rbc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-house ratios to RBC on the *same* houses/seeds (lower is better, 1.0 = RBC)."""
    comp = {k: (kpi[k] + DELTA[k]) / (rbc[k] + DELTA[k]) for k in HOMESCORE_KPIS}
    comp["HomeScore"] = np.mean(np.stack([comp[k] for k in HOMESCORE_KPIS]), axis=0)
    return comp


def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def bootstrap_ci(x: np.ndarray, fn=iqm, reps: int = 2000, alpha: float = 0.05, seed: int = 0):
    """x [runs, houses] or [houses]; stratified over runs (resample houses within each run)."""
    rng = np.random.default_rng(seed)
    x = np.atleast_2d(np.asarray(x))
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, x.shape[1], size=x.shape)
        vals.append(fn(np.take_along_axis(x, idx, axis=1)))
    return fn(x), float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def prob_improvement(x: np.ndarray, y: np.ndarray) -> float:
    """P(X < Y) for lower-is-better scores (Mann-Whitney U / n_x n_y)."""
    u = stats.mannwhitneyu(np.ravel(y), np.ravel(x), alternative="two-sided").statistic
    return float(u / (np.size(x) * np.size(y)))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.ravel(x), np.ravel(y)
    gt = (x[:, None] > y[None, :]).sum()
    lt = (x[:, None] < y[None, :]).sum()
    return float((gt - lt) / (len(x) * len(y)))
