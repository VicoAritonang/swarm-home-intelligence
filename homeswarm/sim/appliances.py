"""Appliance gains and power (docs/04 §3.6).

v1 uses parametric, activity-driven profiles scaled to Indonesian households (fridge,
dispenser always on; TV ↔ relax_tv; rice cooker ↔ cook; laptop ↔ work_study) plus two
deferrable loads scheduled by the Energy Agent rule. Fitting a UK-DALE/REFIT profile bank
(docs/13 §2.3) is a drop-in replacement for :func:`activity_power`.
"""

from __future__ import annotations

import jax.numpy as jnp

from homeswarm.core import estimators as est
from homeswarm.core.constants import ACT

FRIDGE_W = 70.0
DISPENSER_W = 45.0
TV_W = 100.0
RICE_COOKER_W = 350.0
LAPTOP_W = 40.0
PERSON_SENSIBLE_W = 80.0
PERSON_SLEEP_W = 60.0
PERSON_LATENT_W = 45.0
COOK_LATENT_W = 300.0
SHOWER_LATENT_W = 400.0
# appliance index → APPLIANCES in house_gen: tv, rice_cooker, fridge, dispenser, water_heater, washer, ac_monitor
_APPL_W = jnp.array([TV_W, RICE_COOKER_W, FRIDGE_W, DISPENSER_W, 1500.0, 400.0, 0.0])

SHADOW_MULT = jnp.array(est.SHADOW_MULT)


def activity_power(p, occ_onehot, activity, kitchen_idx, living_idx):
    """Returns (q_int_w[Z] sensible appliance+people heat, q_lat_w[Z], p_appl_w scalar, appl_on[7])."""
    occ_zone = occ_onehot  # [O, Z]
    sleeping = activity == ACT["sleep"]
    person_w = jnp.where(sleeping, PERSON_SLEEP_W, PERSON_SENSIBLE_W)
    q_people = (occ_zone * person_w[:, None]).sum(0)
    q_lat = (occ_zone * PERSON_LATENT_W).sum(0)
    in_zone = occ_zone.sum(0) > 0
    relax = ((activity == ACT["relax_tv"])[:, None] & (occ_zone > 0)).any(0)
    cook = ((activity == ACT["cook"])[:, None] & (occ_zone > 0)).any(0)
    work = ((activity == ACT["work_study"])[:, None] & (occ_zone > 0)).sum(0)
    shower = ((activity == ACT["hygiene"])[:, None] & (occ_zone > 0)).any(0)
    tv_on = relax.any()
    rc_on = cook.any()
    z = jnp.arange(q_people.shape[0])
    q_appl = (
        jnp.where(z == kitchen_idx, FRIDGE_W + DISPENSER_W + RICE_COOKER_W * rc_on, 0.0)
        + jnp.where(z == living_idx, TV_W * tv_on, 0.0)
        + LAPTOP_W * work
    )
    q_lat = q_lat + jnp.where(cook, COOK_LATENT_W, 0.0) + jnp.where(shower, SHOWER_LATENT_W, 0.0)
    p_appl = FRIDGE_W + DISPENSER_W + TV_W * tv_on + RICE_COOKER_W * rc_on + LAPTOP_W * work.sum()
    appl_on = jnp.array([tv_on, rc_on, True, True, False, False, False])
    del in_zone
    return q_people + q_appl, q_lat, p_appl, appl_on


def plug_power(p, appl_on, def_running, p_ac_slot):
    """Power read by monitoring plugs per slot [Z, D] (0.1 W resolution happens in the bridge)."""
    kind = p.plug_kind
    on = jnp.concatenate([appl_on[:4], def_running, jnp.zeros(1, bool)])
    w = jnp.where(kind >= 0, _APPL_W[jnp.maximum(kind, 0)] * on[jnp.maximum(kind, 0)], 0.0)
    return w


def ea_rule(p, minute_of_day, tariff_now, p_total_w, def_remaining, def_running, def_done):
    """Energy Agent baseline (π = tariff, docs/11 M7 candidate 1) + deferrable scheduling.

    Starts each released deferrable load when the tariff is at its minimum or when the latest
    feasible start time is reached. Returns (price_level, start[2])."""
    rel = p.deferrable_release
    dl = p.deferrable_deadline
    in_window = (minute_of_day >= rel) & (minute_of_day < dl)
    latest = minute_of_day >= dl - p.deferrable_dur - 1
    cheap = tariff_now <= jnp.min(p.tariff_mult) + 1e-6
    headroom = p_total_w + p.deferrable_w < p.p_cap_w
    start = in_window & ~def_running & ~def_done & ((cheap & headroom) | latest)
    level = est.price_level(jnp, tariff_now, p_total_w, p.p_cap_w)
    return level.astype(jnp.int32), start
