"""Semi-Markov occupant activity model (docs/04 §3.4, docs/15 §5.1).

Tables are indexed ``[persona, hour_bucket, activity(, next_activity)]`` with 6 buckets of 4 h.
* Persona priors are hand-specified schedules (docs/15 §5.2).
* :func:`fit_semi_markov` fits the same tables from labelled activity intervals (CASAS/ARAS,
  docs/13 §2.3) with Dirichlet smoothing; ``scripts/fit_occupants.py`` blends the fit into the
  priors and writes ``data/processed/occupant_params.npz`` which the generator then loads.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.core.constants import ACT, ACTIVITIES, PERSONAS

A = len(ACTIVITIES)
B = 6  # hour buckets (4 h each)
FITTED_PATH = Path(__file__).resolve().parents[2] / "data" / "processed" / "occupant_params.npz"

# Activities during which people move around (PIR-visible)
MOVING_ACTS = np.zeros(A, dtype=bool)
for _a in ("hygiene", "toilet", "cook", "enter_leave", "idle_other"):
    MOVING_ACTS[ACT[_a]] = True

# --- persona priors --------------------------------------------------------------------
#                      sleep hyg toil cook eat work relax e/l idle away
_G = {
    "office": [
        [10, 0.1, 1, 0.05, 0.05, 0.1, 0.2, 0.0, 0.1, 0.0],  # 00-04
        [1, 4, 1, 2, 3, 0.2, 0.5, 0.2, 1, 6],  # 04-08
        [0.2, 0.3, 0.3, 0.2, 0.3, 0.5, 0.5, 0.1, 0.5, 4],  # 08-12
        [0.2, 0.3, 0.3, 0.3, 0.5, 0.5, 0.8, 0.1, 0.5, 2],  # 12-16
        [0.1, 2, 1, 3, 3, 0.5, 4, 0.2, 2, 0.5],  # 16-20
        [6, 2, 1, 0.3, 1, 1, 4, 0.1, 1, 0.1],  # 20-24
    ],
    "wfh": [
        [10, 0.1, 1, 0.05, 0.05, 0.3, 0.3, 0.0, 0.1, 0.0],
        [2, 4, 1, 2, 3, 1, 0.5, 0.1, 1, 0.5],
        [0.1, 0.3, 0.5, 0.5, 0.5, 6, 0.5, 0.1, 1, 0.5],
        [0.2, 0.3, 0.5, 1, 2, 5, 1, 0.1, 1, 0.7],
        [0.1, 2, 1, 3, 3, 1, 4, 0.2, 2, 1],
        [6, 2, 1, 0.3, 1, 1, 4, 0.1, 1, 0.1],
    ],
    "student": [
        [3, 0.5, 1, 0.3, 0.5, 3, 3, 0.1, 1, 0.2],
        [6, 1, 1, 0.3, 0.5, 0.5, 0.5, 0.1, 0.5, 1],
        [2, 3, 1, 1, 2, 1, 1, 0.2, 1, 3],
        [0.5, 0.5, 0.5, 0.5, 1, 2, 1, 0.2, 1, 3],
        [0.3, 1, 1, 1, 2, 1, 3, 0.2, 1, 2],
        [1, 1, 1, 0.5, 1, 4, 4, 0.2, 1, 0.5],
    ],
    "elderly": [
        [10, 0.1, 2, 0.05, 0.05, 0.05, 0.1, 0.0, 0.1, 0.0],
        [0.5, 3, 1, 3, 2, 0.2, 1, 0.1, 2, 0.3],
        [0.3, 0.5, 1, 1, 0.5, 0.3, 3, 0.2, 3, 1.5],
        [1, 0.5, 1, 1, 1.5, 0.3, 3, 0.2, 2, 0.5],
        [0.3, 1.5, 1, 2, 2, 0.2, 3, 0.1, 1.5, 0.2],
        [8, 1, 1, 0.2, 0.5, 0.1, 2, 0.0, 0.5, 0.0],
    ],
    "family_kid": [
        [10, 0.1, 1, 0.05, 0.05, 0.1, 0.2, 0.0, 0.1, 0.0],
        [1, 4, 1, 3, 4, 0.2, 0.5, 0.2, 1, 5],
        [0.2, 0.3, 0.5, 0.5, 0.5, 0.5, 0.5, 0.1, 0.5, 4],
        [0.5, 0.3, 0.5, 0.5, 1, 1, 1.5, 0.1, 1, 1.5],
        [0.1, 2, 1, 3, 3, 2, 4, 0.2, 2, 0.5],
        [5, 2, 1, 0.3, 1, 1, 3, 0.1, 1, 0.1],
    ],
}

# median durations (minutes) per activity
_DUR = np.array([420, 15, 5, 35, 25, 90, 60, 2, 20, 180], dtype=float)
_DUR_SIGMA = np.array([0.25, 0.4, 0.4, 0.35, 0.35, 0.5, 0.6, 0.3, 0.7, 0.4])

# Structural affinities S[a, a'] (multiplicative on attractiveness)
_S = np.ones((A, A))
np.fill_diagonal(_S, 0.0)
_S[ACT["cook"], ACT["eat"]] = 6.0
_S[ACT["sleep"], ACT["toilet"]] = 3.0
_S[ACT["sleep"], ACT["hygiene"]] = 3.0
_S[ACT["toilet"], ACT["sleep"]] = 3.0
_S[ACT["away"], ACT["enter_leave"]] = 30.0
_S[ACT["enter_leave"], ACT["enter_leave"]] = 0.0


def default_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trans = np.zeros((len(PERSONAS), B, A, A))
    mu = np.zeros((len(PERSONAS), B, A))
    sig = np.zeros((len(PERSONAS), B, A))
    for pi, name in enumerate(PERSONAS):
        g = np.asarray(_G[name], dtype=float) + 1e-3
        for b in range(B):
            m = g[b][None, :] * _S
            trans[pi, b] = m / m.sum(axis=1, keepdims=True)
            d = _DUR.copy()
            if b not in (0, 5):
                d[ACT["sleep"]] = 60.0 if b != 1 else 120.0  # naps / early-morning dozing
            if name == "office" and b in (1, 2):
                d[ACT["away"]] = 570.0
            elif name == "family_kid" and b in (1, 2):
                d[ACT["away"]] = 480.0
            elif name == "student" and b in (2, 3):
                d[ACT["away"]] = 240.0
            elif name in ("wfh", "elderly"):
                d[ACT["away"]] = 90.0
            else:
                d[ACT["away"]] = 150.0
            if name == "elderly" and b in (0, 5):
                d[ACT["sleep"]] = 480.0
            if name == "student" and b == 0:
                d[ACT["sleep"]] = 360.0
            mu[pi, b] = np.log(d)
            sig[pi, b] = _DUR_SIGMA
    return trans.astype(np.float32), mu.astype(np.float32), sig.astype(np.float32)


def fit_semi_markov(
    intervals: Iterable[tuple[float, float, int]], alpha: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Fit (trans[B,A,A], mu[B,A], sigma[B,A]) from (start_min_abs, end_min_abs, activity) rows.

    Transitions are counted per hour bucket of the *start* of the next activity, Dirichlet
    smoothed with ``alpha``; durations are log-normal MLE per (bucket, activity) with a pooled
    fallback when a cell has < 5 samples. Also returns raw durations per activity (for KS tests).
    """
    rows = sorted(intervals)
    counts = np.full((B, A, A), alpha)
    for b in range(B):
        np.fill_diagonal(counts[b], 0.0)
    durs: dict[tuple[int, int], list[float]] = {}
    pooled: dict[int, list[float]] = {}
    for i, (s, e, a) in enumerate(rows):
        d = max(1.0, e - s)
        b = int((s % 1440) // 240)
        durs.setdefault((b, a), []).append(d)
        pooled.setdefault(a, []).append(d)
        if i + 1 < len(rows):
            s2, _e2, a2 = rows[i + 1]
            if a2 != a and s2 - e < 120:  # only contiguous transitions
                counts[int((s2 % 1440) // 240), a, a2] += 1
    trans = counts / counts.sum(axis=2, keepdims=True)
    mu = np.zeros((B, A))
    sig = np.zeros((B, A))
    for a in range(A):
        pool = np.log(np.asarray(pooled.get(a, [_DUR[a]])))
        pm, ps = pool.mean(), max(pool.std(), 0.15)
        for b in range(B):
            x = durs.get((b, a))
            if x is not None and len(x) >= 5:
                lx = np.log(np.asarray(x))
                mu[b, a], sig[b, a] = lx.mean(), max(lx.std(), 0.15)
            else:
                mu[b, a], sig[b, a] = pm, ps
    raw = {a: np.asarray(v) for a, v in pooled.items()}
    return trans.astype(np.float32), mu.astype(np.float32), sig.astype(np.float32), raw


def load_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if FITTED_PATH.exists():
        z = np.load(FITTED_PATH)
        return z["trans"], z["mu"], z["sigma"], "casas_fit+persona_prior"
    t, m, s = default_tables()
    return t, m, s, "persona_prior"


# --- JAX step ----------------------------------------------------------------------------
def occupant_step(key, p, activity, zone, target_zone, remaining, minute_of_day):
    """Advance occupants one minute. Returns (activity, zone, target_zone, remaining, moving, new_act)."""
    k1, k2 = jax.random.split(key)
    n_occ = activity.shape[0]
    hb = (minute_of_day // 240).astype(jnp.int32)
    rem = remaining - 1.0
    need = (rem <= 0) & p.occ_mask
    probs = p.trans[p.persona, hb, activity]  # [O, A]
    nxt = jax.random.categorical(k1, jnp.log(probs + 1e-9))
    mu = p.dur_mu[p.persona, hb, nxt]
    sg = p.dur_sigma[p.persona, hb, nxt]
    dur = jnp.clip(jnp.exp(mu + sg * jax.random.normal(k2, (n_occ,))), 1.0, 900.0)
    new_act = jnp.where(need, nxt, activity)
    new_rem = jnp.where(need, dur, rem)
    # arrive if in transit
    in_transit = zone != target_zone
    zone1 = jnp.where(in_transit, target_zone, zone)
    tgt = jnp.where(need, p.act_zone[jnp.arange(n_occ), new_act], target_zone)
    corr = p.corridor_idx
    via_corr = need & (tgt != zone1) & (corr >= 0) & (tgt >= 0) & (zone1 >= 0) & (tgt != corr) & (zone1 != corr)
    zone2 = jnp.where(via_corr, corr, jnp.where(need, tgt, zone1))
    zone2 = jnp.where(p.occ_mask, zone2, -1)
    tgt = jnp.where(p.occ_mask, tgt, -1)
    moving = need | in_transit | via_corr | jnp.asarray(MOVING_ACTS)[new_act]
    return new_act, zone2, tgt, new_rem, moving & p.occ_mask, need
