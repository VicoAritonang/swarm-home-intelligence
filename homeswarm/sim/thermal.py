"""Multi-zone 2R2C thermal model with AC and a 1-state humidity model (docs/15 §3).

Explicit Euler with ``N_SUB`` sub-steps of ``DT_SUB`` seconds inside the 60 s agent step.
Every heat flow is also returned in a ledger so tests can check the energy balance.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

from homeswarm.core.constants import DC

DT_SUB = 10.0
N_SUB = 6
H_FG = 2.45e6  # J/kg latent heat
AC_LATENT_FRAC = 0.25
AC_FAN_W = 30.0
HYST_C = 0.5


class Ledger(NamedTuple):
    q_out_j: jnp.ndarray  # [Z] heat from outdoor (envelope + infiltration)
    q_adj_j: jnp.ndarray  # [Z] heat from adjacent zones
    q_sol_j: jnp.ndarray  # [Z] solar
    q_int_j: jnp.ndarray  # [Z] internal gains (people, appliances, lamps, fans)
    q_ac_j: jnp.ndarray  # [Z] sensible heat removed by AC (positive = removed)
    q_ac_total_j: jnp.ndarray  # [Z] sensible + latent removed
    e_ac_el_j: jnp.ndarray  # [Z] AC electrical energy
    du_j: jnp.ndarray  # [Z] change of stored energy C_a ΔT_a + C_m ΔT_m


def ac_capacity(cap_nom, t_out):
    return cap_nom * (1.0 - 0.015 * jnp.maximum(t_out - 35.0, 0.0))


def ac_cop(cop_nom, t_out, t_air):
    cop = cop_nom * (1.0 - 0.025 * (t_out - 35.0)) * (1.0 - 0.015 * (27.0 - t_air))
    return jnp.clip(cop, 1.8, 5.0)


def sat_humidity_ratio(t_c):
    p_ws = 610.94 * jnp.exp(17.625 * t_c / (t_c + 243.04))
    return 0.622 * p_ws / (101325.0 - p_ws)


def rh_from(t_c, w):
    return jnp.clip(100.0 * w / sat_humidity_ratio(t_c), 0.0, 100.0)


def w_from(t_c, rh):
    return sat_humidity_ratio(t_c) * rh / 100.0


def compressor(is_ac, inverter, ac_on, setpoint, t_air, comp_prev):
    """Internal thermostat of the AC unit (non-inverter hysteresis, inverter P-control)."""
    t = t_air[:, None]
    bang = jnp.where(t > setpoint + HYST_C, 1.0, jnp.where(t < setpoint - HYST_C, 0.0, comp_prev))
    inv = jnp.where(t < setpoint - HYST_C, 0.0, jnp.clip(0.3 + 0.5 * (t - setpoint + HYST_C), 0.3, 1.0))
    u = jnp.where(inverter, inv, bang)
    return jnp.where(is_ac & ac_on, u, 0.0)


def step(p, t_air, t_mass, w_hum, comp, ac_on, setpoint, q_sol_air, q_sol_mass, q_int, q_lat_int, t_out, w_out):
    """Advance one 60 s agent step. Returns (t_air, t_mass, w_hum, comp, p_ac_el[Z,D], ledger)."""
    is_ac = p.dev_class == DC["ac"]
    zm = p.zone_mask
    m_air = 1.2 * p.volume_m3
    m_inf = m_air * p.ach / 3600.0
    led = Ledger(*(jnp.zeros_like(t_air) for _ in range(8)))
    e_ac_el_slot = jnp.zeros_like(comp)
    ta, tm, w, u = t_air, t_mass, w_hum, comp
    for _ in range(N_SUB):
        u = compressor(is_ac, p.ac_inverter, ac_on, setpoint, ta, u)
        cap = ac_capacity(p.ac_cap_w, t_out)  # [Z, D]
        q_tot_slot = cap * u
        cop = ac_cop(p.ac_cop, t_out, ta[:, None])
        p_el_slot = jnp.where(is_ac & ac_on, q_tot_slot / cop + AC_FAN_W, 0.0)
        q_sens = (q_tot_slot * (1 - AC_LATENT_FRAC)).sum(-1)
        q_lat_ac = (q_tot_slot * AC_LATENT_FRAC).sum(-1)
        q_o = p.ua_ao * (t_out - ta)
        q_adj = (p.adj_ua * (ta[None, :] - ta[:, None])).sum(-1)
        q_am = p.ua_am * (tm - ta)
        d_ta = (q_am + q_o + q_adj + q_sol_air + q_int - q_sens) / p.c_air
        d_tm = (-q_am + q_sol_mass) / p.c_mass
        ta_new = jnp.where(zm, ta + DT_SUB * d_ta, ta)
        tm_new = jnp.where(zm, tm + DT_SUB * d_tm, tm)
        dw = (m_inf * (w_out - w) + (q_lat_int - q_lat_ac) / H_FG) / m_air
        w = jnp.where(zm, jnp.clip(w + DT_SUB * dw, 0.003, 0.03), w)
        dt = DT_SUB
        led = Ledger(
            led.q_out_j + q_o * dt,
            led.q_adj_j + q_adj * dt,
            led.q_sol_j + (q_sol_air + q_sol_mass) * dt,
            led.q_int_j + q_int * dt,
            led.q_ac_j + q_sens * dt,
            led.q_ac_total_j + q_tot_slot.sum(-1) * dt,
            led.e_ac_el_j + (p_el_slot - jnp.where(is_ac & ac_on, AC_FAN_W, 0.0)).sum(-1) * dt,
            led.du_j + p.c_air * (ta_new - ta) + p.c_mass * (tm_new - tm),
        )
        e_ac_el_slot = e_ac_el_slot + p_el_slot * dt
        ta, tm = ta_new, tm_new
    p_ac_w = e_ac_el_slot / (N_SUB * DT_SUB)
    return ta, tm, w, u, p_ac_w, led
