"""Room-Agent observation builder, identical in sim (``xp = jax.numpy``) and runtime (``xp = numpy``).

Layout (docs/15 §6.1)::

    global(18) | self_zone(30) | neighbor(7) x MAX_NEIGHBORS | device(13) x MAX_DEV_PER_ZONE

All functions broadcast over arbitrary leading batch dimensions.
"""

from __future__ import annotations

from typing import Any

from homeswarm.core.constants import (
    DEV_DIM,
    GLOBAL_DIM,
    N_DEVICE_CLASSES,
    NEIGH_DIM,
    ZONE_DIM,
)

TWO_PI = 6.283185307179586

# Normalisation constants (kept with the model; docs/16 §5 stores running stats on top)
T_REF_C, T_SCALE_C = 26.0, 4.0
RH_REF, RH_SCALE = 60.0, 20.0
LUX_LOG_SCALE = 7.0  # log1p(1100) ≈ 7
TOUT_REF_C, TOUT_SCALE_C = 28.0, 5.0
GHI_SCALE = 1000.0
DEBT_SCALE = 30.0  # degree-minutes
POWER_SCALE_W = 2000.0


def _log_lux(xp: Any, lux: Any) -> Any:
    return xp.log1p(xp.maximum(lux, 0.0)) / LUX_LOG_SCALE


def global_features(
    xp: Any,
    minute_of_day: Any,
    day_of_week: Any,
    tariff_mult: Any,
    price_mult: Any,
    t_out_c: Any,
    ghi_wm2: Any,
    t_out_fc_c: Any,
    ghi_fc_wm2: Any,
    rh_out: Any,
    w: Any,
) -> Any:
    """docs/15 §6.1 lists 17 scalars for a "18-dim" token; outdoor RH is the 18th (tropics)."""
    h = minute_of_day / 1440.0
    d = day_of_week / 7.0
    weekend = (day_of_week >= 5).astype(xp.float32)
    scal = xp.stack(
        [
            xp.sin(TWO_PI * h),
            xp.cos(TWO_PI * h),
            xp.sin(TWO_PI * d),
            xp.cos(TWO_PI * d),
            weekend,
            tariff_mult - 1.0,
            price_mult - 1.0,
            (t_out_c - TOUT_REF_C) / TOUT_SCALE_C,
            ghi_wm2 / GHI_SCALE,
            (t_out_fc_c - TOUT_REF_C) / TOUT_SCALE_C,
            ghi_fc_wm2 / GHI_SCALE,
            (rh_out - RH_REF) / RH_SCALE,
        ],
        axis=-1,
    )
    out = xp.concatenate([scal, w], axis=-1)
    assert out.shape[-1] == GLOBAL_DIM
    return out


def zone_features(
    xp: Any,
    temp_c: Any,
    rh: Any,
    lux: Any,
    presence_p: Any,
    n_est: Any,  # [..., 4]
    act_p: Any,  # [..., 10]
    occ_fc: Any,  # [..., 3]  p(occupied) at +15/+30/+60 min
    comfort_debt: Any,
    t_pref_est_c: Any,
    lux_target_est: Any,
    min_since_override: Any,
    mode_onehot: Any,  # [..., 5]
) -> Any:
    scal = xp.stack(
        [
            (temp_c - T_REF_C) / T_SCALE_C,
            (rh - RH_REF) / RH_SCALE,
            _log_lux(xp, lux),
            presence_p,
        ],
        axis=-1,
    )
    tail = xp.stack(
        [
            xp.minimum(comfort_debt / DEBT_SCALE, 3.0),
            (t_pref_est_c - T_REF_C) / T_SCALE_C,
            _log_lux(xp, lux_target_est),
            xp.minimum(min_since_override, 120.0) / 120.0,
        ],
        axis=-1,
    )
    out = xp.concatenate([scal, n_est, act_p, occ_fc, tail, mode_onehot], axis=-1)
    assert out.shape[-1] == ZONE_DIM
    return out


def neighbor_features(
    xp: Any,
    presence_p: Any,
    next_zone_p: Any,
    temp_c: Any,
    comfort_debt: Any,
    intent: Any,  # [..., 2] (cooling intent, lighting intent) in [0,1]
    staleness_s: Any,
    valid: Any,  # bool mask: neighbour slot exists
) -> Any:
    scal = xp.stack(
        [
            presence_p,
            next_zone_p,
            (temp_c - T_REF_C) / T_SCALE_C,
            xp.minimum(comfort_debt / DEBT_SCALE, 3.0),
        ],
        axis=-1,
    )
    stale = xp.minimum(staleness_s / 600.0, 1.0)[..., None]
    out = xp.concatenate([scal, intent, stale], axis=-1)
    out = out * valid[..., None].astype(out.dtype)
    assert out.shape[-1] == NEIGH_DIM
    return out


def device_features(
    xp: Any,
    dev_class: Any,  # int [...], 0 = empty slot
    on: Any,
    level: Any,
    aux: Any,
    available: Any,
    min_since_switch: Any,
    power_w: Any,
) -> Any:
    onehot = (dev_class[..., None] == xp.arange(N_DEVICE_CLASSES)).astype(xp.float32)
    present = (dev_class > 0).astype(xp.float32)
    scal = xp.stack(
        [
            on.astype(xp.float32),
            level,
            aux,
            xp.zeros_like(level),
            available.astype(xp.float32),
            xp.minimum(min_since_switch, 30.0) / 30.0,
            power_w / POWER_SCALE_W,
        ],
        axis=-1,
    )
    out = xp.concatenate([onehot, scal * present[..., None]], axis=-1)
    assert out.shape[-1] == DEV_DIM
    return out


def assemble(xp: Any, glob: Any, zone: Any, neigh: Any, dev: Any) -> Any:
    """Concatenate tokens; neigh: [..., N, 7], dev: [..., D, 13]."""
    lead = zone.shape[:-1]
    return xp.concatenate(
        [
            xp.broadcast_to(glob, lead + (glob.shape[-1],)),
            zone,
            neigh.reshape(lead + (-1,)),
            dev.reshape(lead + (-1,)),
        ],
        axis=-1,
    )


# Map field order published per zone (sim + runtime): see N_MAP_FIELDS
MAP_FIELDS = ("presence_p", "temp", "comfort_debt", "next_zone_p", "intent_cool", "intent_light")


def neighbor_decay(xp: Any, vals: Any, age_s: Any, half_life_s: Any, own_temp: Any, decay: Any) -> Any:
    """Pheromone-style evaporation of stale neighbour fields towards an uninformative prior.

    vals [..., N, 6] in MAP_FIELDS order, age_s [..., N], own_temp [...]. ``decay`` False → raw."""
    conf = xp.exp(-0.6931471805599453 * age_s / half_life_s)
    zeros = xp.zeros_like(age_s)
    prior = xp.stack(
        [zeros + 0.3, zeros, xp.broadcast_to(own_temp[..., None], age_s.shape), zeros, zeros, zeros], axis=-1
    )
    blended = conf[..., None] * vals + (1.0 - conf[..., None]) * prior
    return xp.where(decay, blended, vals)
