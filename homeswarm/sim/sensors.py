"""Sensor physics + fault injection (docs/04 §3.7, docs/15 §8).

``raw_signals`` produces what a physical sensor would emit (PIR trigger, LD2410 detection and
energy, noisy temperature/RH/lux). Estimation from those signals (M1 baseline etc.) lives in
``homeswarm.core.estimators`` so the sandbox's virtual ESP32 nodes run the identical code.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

PIR_P_MOVING = 0.95
PIR_P_STILL = 0.10
MMW_P_MOVING = 0.98
MMW_P_STILL = 0.90
MMW_FP = 0.01
MMW_FP_FAN = 0.04
TEMP_SIGMA = 0.2
RH_SIGMA = 2.0
LUX_SIGMA = 0.05
DRIFT_PER_STEP = 0.1 / (7 * 1440)


class Raw(NamedTuple):
    pir: jnp.ndarray  # bool [Z]
    mmwave: jnp.ndarray  # bool [Z]
    mmw_energy: jnp.ndarray  # [Z] ~ number of people seen
    temp_c: jnp.ndarray  # [Z]
    rh: jnp.ndarray  # [Z]
    lux: jnp.ndarray  # [Z]
    door: jnp.ndarray  # bool [Z]
    valid: jnp.ndarray  # bool [Z] reading arrived (dropout → False)


def raw_signals(key, p, n_moving, n_still, n_people, fan_on_zone, t_air, rh, lux, temp_bias, last_temp,
                pir_stuck, door_open):
    ks = jax.random.split(key, 8)
    z = t_air.shape[0]
    p_pir = 1.0 - (1.0 - PIR_P_MOVING) ** n_moving * (1.0 - PIR_P_STILL) ** n_still
    pir = (jax.random.uniform(ks[0], (z,)) < p_pir) & p.has_pir & ~pir_stuck
    p_mmw_true = 1.0 - (1.0 - MMW_P_MOVING) ** n_moving * (1.0 - MMW_P_STILL) ** n_still
    fp = jnp.where(fan_on_zone, MMW_FP_FAN, MMW_FP)
    mmw = (jax.random.uniform(ks[1], (z,)) < 1.0 - (1.0 - p_mmw_true) * (1.0 - fp)) & p.has_mmwave
    energy = jnp.where(mmw, n_people + 0.4 * jax.random.normal(ks[2], (z,)), 0.0)
    temp = jnp.round((t_air + temp_bias + TEMP_SIGMA * jax.random.normal(ks[3], (z,))) * 10) / 10
    rh_m = jnp.clip(rh + RH_SIGMA * jax.random.normal(ks[4], (z,)), 0, 100)
    lux_m = jnp.maximum(lux * (1 + LUX_SIGMA * jax.random.normal(ks[5], (z,))), 0.0)
    valid = jax.random.uniform(ks[6], (z,)) >= p.sensor_dropout_p
    temp = jnp.where(valid & p.has_temp, temp, last_temp)
    return Raw(pir, mmw, energy, temp, rh_m, lux_m, door_open, valid)


def drift(key, temp_bias, zone_mask):
    sign = jnp.where(jax.random.uniform(key, temp_bias.shape) < 0.5, -1.0, 1.0)
    return jnp.where(zone_mask, temp_bias + 0.0 * sign + DRIFT_PER_STEP, temp_bias)


def perception_activity(key, true_act_zone_onehot, occupied, sensed, quality=0.6):
    """Surrogate for M2 output: noisy mixture of the true activity distribution (per zone).

    ``true_act_zone_onehot`` [Z, A] = activity histogram of occupants in the zone."""
    z, a = true_act_zone_onehot.shape
    noise = jax.random.dirichlet(key, jnp.ones(a), (z,))
    truth = true_act_zone_onehot / jnp.maximum(true_act_zone_onehot.sum(-1, keepdims=True), 1e-6)
    est = quality * truth + (1 - quality) * noise
    unknown = jnp.ones(a) / a
    away = jnp.zeros(a).at[-1].set(1.0)
    est = jnp.where(occupied[:, None], est, 0.7 * away + 0.3 * unknown)
    return jnp.where(sensed[:, None], est, unknown)
