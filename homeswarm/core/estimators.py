"""Lightweight estimators shared by sim, virtual sensor nodes and peers (xp-agnostic).

These are the *baseline* versions of models in docs/11 so the whole loop runs end to end
before the learned models exist:

* :func:`presence_update` — M1 baseline (Bayesian PIR + mmWave fusion, "OR(PIR, LD2410)"++)
* :func:`habit_update` / :func:`habit_forecast` — M4 baseline ("histogram per jam (kebiasaan)")
* :func:`pref_update` — M8 baseline (EMA of override set-points; the Thompson bandit lives in
  ``homeswarm.agents.preference_bandit``)
* :func:`comfort_debt_update`, :func:`infer_mode`
"""

from __future__ import annotations

from typing import Any

# M1 baseline parameters (log-odds fusion)
P_FLOOR = 0.02
DECAY_WITH_MMWAVE = 0.55  # mmWave sees still people → absence of detection is informative
DECAY_PIR_ONLY = 0.90  # PIR misses still people → decay slowly
HIT_PIR = 0.85
HIT_MMWAVE = 0.92


def presence_update(
    xp: Any, p_prev: Any, pir: Any, mmwave: Any, has_pir: Any, has_mmwave: Any, door: Any | None = None
) -> Any:
    """One-minute update of p(presence). Inputs broadcast; booleans for detections/sensors."""
    pir_hit = pir & has_pir
    mmw_hit = mmwave & has_mmwave
    p = p_prev
    p = xp.where(pir_hit, 1.0 - (1.0 - p) * (1.0 - HIT_PIR), p)
    p = xp.where(mmw_hit, 1.0 - (1.0 - p) * (1.0 - HIT_MMWAVE), p)
    no_hit = ~(pir_hit | mmw_hit)
    decay = xp.where(has_mmwave, DECAY_WITH_MMWAVE, DECAY_PIR_ONLY)
    p = xp.where(no_hit, p * decay, p)
    if door is not None:
        p = xp.where(door, xp.maximum(p, 0.5), p)
    sensed = has_pir | has_mmwave
    return xp.where(sensed, xp.clip(p, P_FLOOR, 0.999), 0.5)


def n_est_from(xp: Any, presence_p: Any, mmw_energy: Any) -> Any:
    """Crude people-count distribution [p0, p1, p2, p3+] from presence and mmWave energy."""
    n_hat = xp.clip(mmw_energy, 0.0, 3.0)
    k = xp.arange(4)
    logits = -2.0 * (k - n_hat[..., None]) ** 2
    dist = xp.exp(logits - logits.max(axis=-1, keepdims=True))
    dist = dist / dist.sum(axis=-1, keepdims=True)
    occ = dist.at[..., 0].set(0.0) if hasattr(dist, "at") else _np_zero0(dist)
    occ = occ / xp.maximum(occ.sum(axis=-1, keepdims=True), 1e-6)
    p = presence_p[..., None]
    empty = (k == 0).astype(occ.dtype)
    return p * occ + (1.0 - p) * empty


def _np_zero0(a: Any) -> Any:
    b = a.copy()
    b[..., 0] = 0.0
    return b


# ---------------------------------------------------------------- M4 baseline
HABIT_ALPHA = 0.08


def habit_update(xp: Any, hist: Any, hour: Any, occupied_p: Any) -> Any:
    """hist: [..., 24] EMA of occupancy per hour-of-day; hour: int [...]."""
    onehot = (xp.arange(24) == hour[..., None]).astype(hist.dtype)
    return hist + HABIT_ALPHA * onehot * (occupied_p[..., None] - hist)


def habit_forecast(xp: Any, hist: Any, minute_of_day: Any, horizons_min: tuple[int, ...] = (15, 30, 60)) -> Any:
    hrs = [((minute_of_day + h) // 60) % 24 for h in horizons_min]
    cols = [xp.take_along_axis(hist, xp.asarray(hh).astype(xp.int32)[..., None], axis=-1)[..., 0] for hh in hrs]
    return xp.stack(cols, axis=-1)


# ---------------------------------------------------------------- M8 baseline
PREF_PRIOR_C = 25.5


def pref_update(xp: Any, est: Any, observed: Any, has_obs: Any, rate: float = 0.3) -> Any:
    return xp.where(has_obs, est + rate * (observed - est), est)


# ---------------------------------------------------------------- misc
def comfort_debt_update(xp: Any, debt: Any, discomfort: Any, decay: float = 0.95) -> Any:
    return decay * debt + discomfort


def infer_mode(xp: Any, act_p_sleep: Any, house_presence_max: Any, eco: Any) -> Any:
    """One-hot over MODES = (normal, sleep, away, eco, comfort)."""
    sleep = act_p_sleep > 0.5
    away = house_presence_max < 0.2
    idx = xp.where(away, 2, xp.where(sleep, 1, xp.where(eco, 3, 0)))
    return (idx[..., None] == xp.arange(5)).astype(xp.float32)


def comfort_estimate(xp: Any, presence_p: Any, temp_c: Any, t_pref_est: Any, fan_on: Any, band: float = 1.0) -> Any:
    """Observable thermal-discomfort estimate (°C) used for ``comfort_debt`` — never ground truth."""
    t_eff = temp_c - 1.5 * fan_on
    return presence_p * xp.maximum(xp.abs(t_eff - t_pref_est) - band, 0.0)


def price_level(xp: Any, tariff_mult: Any, p_total_w: Any, p_cap_w: Any) -> Any:
    """Energy Agent baseline shadow price level 0..6 (π = tariff, raised near the power cap)."""
    lvl = xp.round((tariff_mult - 0.5) / 0.25 + 4.0 * xp.maximum(p_total_w / p_cap_w - 0.8, 0.0))
    return xp.clip(lvl, 0, 6)


SHADOW_MULT = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)
