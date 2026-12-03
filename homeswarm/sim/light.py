"""Daylight + lamp illuminance and visual discomfort (docs/15 §4).

Calibration note: docs/15 suggests k_dl ≈ 50–120 lux per (W/m²·m²/m²). With tropical
irradiance that yields 5–15 klux indoors, so v1 uses k_dl ∈ [5, 12] (≈ daylight factor
2–5 %), giving 50–800 lux near windows. Lamp lux uses UF × a task-plane factor (2–3) because
the occupant's work plane is closer to the luminaire than the room average. Both are
re-fit in Phase 5 calibration.
"""

from __future__ import annotations

import jax.numpy as jnp

from homeswarm.core.constants import ACTIVITIES, DC, LUX_TARGET

TAU_CURTAIN_LUX = 0.85
LAMP_EFFICACY_LM_W = 100.0

_TARGET = jnp.array([LUX_TARGET[a][0] for a in ACTIVITIES])
_TOL_LO = jnp.array([max(LUX_TARGET[a][1], 1e-3) for a in ACTIVITIES])
_TOL_HI = jnp.array([max(LUX_TARGET[a][2], 1e-3) for a in ACTIVITIES])
SLEEP = ACTIVITIES.index("sleep")
AWAY = ACTIVITIES.index("away")


def daylight(p, i_vert, curtain_closed):
    """i_vert [4] W/m² on N/E/S/W; curtain_closed [Z] in [0, 1] → lux [Z]."""
    irr = i_vert[p.win_orient]  # [Z, 2]
    per_win = p.k_daylight[:, None] * irr * p.win_area / p.area_m2[:, None]
    return per_win.sum(-1) * (1.0 - TAU_CURTAIN_LUX * curtain_closed)


def lamp_lux(p, dev_on, dev_level):
    is_lamp = p.dev_class == DC["lamp"]
    lm = jnp.where(is_lamp & dev_on, p.lamp_lm * dev_level, 0.0).sum(-1)
    return lm * p.lamp_uf / p.area_m2


def lamp_power(p, dev_on, dev_level):
    is_lamp = p.dev_class == DC["lamp"]
    return jnp.where(is_lamp & dev_on, p.lamp_lm * dev_level / LAMP_EFFICACY_LM_W, 0.0)  # [Z, D]


def target_lux(activity, lux_mult):
    return _TARGET[activity] * lux_mult


def visual_discomfort(lux, activity, lux_mult):
    """Per-occupant visual discomfort (docs/15 §4); lux & activity are per occupant."""
    tgt = _TARGET[activity] * lux_mult
    lo = tgt * _TOL_LO[activity]
    hi = tgt * _TOL_HI[activity]
    lx = lux + 1.0
    vd = jnp.where(lx < lo, jnp.log(lo / lx), jnp.where(lx > hi, jnp.log(lx / jnp.maximum(hi, 1.0)), 0.0))
    vd_sleep = jnp.maximum(lux - 5.0, 0.0) / 5.0
    vd = jnp.where(activity == SLEEP, jnp.minimum(vd_sleep, 5.0), vd)
    return jnp.where(activity == AWAY, 0.0, vd)
