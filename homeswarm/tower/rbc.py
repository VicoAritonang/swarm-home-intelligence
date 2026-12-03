"""Rule-based baselines for TowerSwarm (docs/22 §4). Both read only what a BMS can sense.

* :func:`bms_schedule` — how a typical Jakarta apartment tower is run today: fixed schedules, lobby and
  enclosed corridors lit and cooled 24/7, basement lights always on, constant ventilation, pumps on
  float switches, EVs charge at full power on plug-in, pool pump on a timer, all lifts in service.
* :func:`smart_rbc` — a strong hand-tuned controller (the "expert" the learners must beat): presence and
  daylight-aware lighting, CO₂/CO demand-controlled ventilation, occupancy- and event-aware AC with
  WBP set-back, battery peak shaving, off-peak pumping, valley-filling EV charging, unit demand-flex
  (switch off AC left running in empty units, relax set-point by 1 °C during WBP), lift parking at night.
  It is also the local reflex an edge peer falls back to when its compute node is down.

Signature: ``f(p, st, tf) -> actions int [Z, N_HEADS]`` (single tower; vmap for batches).
"""

from __future__ import annotations

import jax.numpy as jnp

from homeswarm.tower import spec as S

U, Z, H = S.MAX_UNITS, S.MAX_Z, S.N_HEADS
B = S.BUILDING_SLOT
TZ = S.TZ


def _sp_idx(sp):
    return jnp.clip(jnp.round(sp - 23.0).astype(jnp.int32) + 1, 1, 6)


def bms_schedule(p, st, tf):
    zt = p.ztype
    h = tf.mod / 60.0
    a = jnp.zeros((Z, H), jnp.int32)
    always = (zt == TZ["lobby"]) | (zt == TZ["corridor"]) | (zt == TZ["lift_lobby"])
    day = (h >= 6) & (h < 22)
    office = (h >= 8) & (h < 17)
    ev_soon = ((p.event_start - st.t <= 12) & (st.t < p.event_end) & (p.event_start >= 0)).any()
    ac_on = jnp.where(always, True, jnp.where(zt == TZ["office"], office, jnp.where(zt == TZ["hall"], ev_soon, day)))
    sp = jnp.where((zt == TZ["corridor"]) | (zt == TZ["lift_lobby"]), 25.0, 24.0)
    a = a.at[:, 0].set(jnp.where(ac_on & p.has_ac, _sp_idx(sp), 0))
    lit = jnp.where(always | (zt == TZ["basement"]), True, jnp.where(zt == TZ["office"], office,
                                                                     jnp.where(zt == TZ["hall"], ev_soon, day)))
    a = a.at[:, 1].set(jnp.where(lit, 5, jnp.where(p.egress, 1, 0)))
    a = a.at[:, 2].set(1)
    a = a.at[:U].set(0)
    # building: float-switch pumps, pool timer 08–16, EV full power, all lifts, no battery use
    tank_f = st.tank / p.tank_m3
    n_tr = jnp.where(tank_f < 0.3, 2, jnp.where((tank_f < 0.5) | ((st.pump_on > 0) & (tank_f < 0.95)), 1, 0))
    pool = (h >= 8) & (h < 16)
    pump_opt = jnp.where(pool, 3 + n_tr, n_tr)
    a = a.at[B].set(jnp.array([0, 0, 4, 0, 2]).at[1].set(pump_opt))
    return a


def smart_rbc(p, st, tf):
    zt = p.ztype
    h = tf.mod / 60.0
    a = jnp.zeros((Z, H), jnp.int32)
    occupied = (st.people_est > 0.3) | (st.presence > 0.5)
    hb = st.habit[jnp.arange(Z), (tf.hour + 1) % 24]
    expected = hb > 0.5
    hall = zt == TZ["hall"]
    ev_soon = ((p.event_start - st.t <= 6) & (st.t < p.event_end) & (p.event_start >= 0)).any()
    transit = (zt == TZ["corridor"]) | (zt == TZ["lift_lobby"])
    lobby = zt == TZ["lobby"]
    need = jnp.where(hall, ev_soon, occupied | expected)
    need = jnp.where(lobby, (h >= 5.5) & (h < 23.5) | occupied, need)
    need = jnp.where(transit, occupied | (st.t_sens > 28.5), need)
    sp = jnp.where(transit, 26.0, 25.0) + jnp.where(tf.is_wbp, 1.0, 0.0)
    a = a.at[:, 0].set(jnp.where(need & p.has_ac, _sp_idx(sp), 0))
    # lighting: daylight harvesting + mmWave presence with long hold
    lux_dl_ok = (st.people_est >= 0) & (tf.ghi > 250) & (p.win_area.sum(-1) / p.area > 0.15)
    light = jnp.where(lux_dl_ok, jnp.where(p.egress, 1, 0), 3)
    a = a.at[:, 1].set(light)
    # DCV
    vent = jnp.where(st.co2 > 900, 2, jnp.where(st.co2 < 650, 0, 1))
    vent = jnp.where(zt == TZ["basement"], jnp.where(st.co > 20, 2, jnp.where(st.co > 8, 1, 0)), vent)
    a = a.at[:, 2].set(vent)
    # units in the flex programme
    occ_u = st.people[:U] > 0.5
    dr = jnp.where(~occ_u & st.unit_res_on & (st.empty_min >= 30), 4,
                   jnp.where(occ_u & st.unit_res_on & tf.is_wbp, 1, 0))
    a = a.at[:U].set(jnp.zeros((U, H), jnp.int32).at[:, 0].set(dr))
    # building agent
    soc_f = st.soc / jnp.maximum(p.bess_kwh, 1.0)
    pv_surplus = (tf.ghi > 450) & (h > 9) & (h < 15)
    night = (h < 5.5)
    bess = jnp.where(tf.is_wbp & (soc_f > 0.15), 4, jnp.where((pv_surplus | night) & (soc_f < 0.93), 2, 0))
    tank_f = st.tank / p.tank_m3
    n_tr = jnp.where(tf.is_wbp, jnp.where(tank_f < 0.25, 1, 0),
                     jnp.where(tank_f < 0.55, 2, jnp.where(tank_f < 0.9, 1, 0)))
    pool = (h >= 9) & (h < 17)
    pump_opt = jnp.where(pool, 3 + n_tr, n_tr)
    ev = jnp.where(tf.is_wbp, 0, jnp.where((h >= 22) | (h < 6), 4, 2))
    flex = jnp.where(tf.is_wbp, 2, 0)
    cars = jnp.where((h >= 0) & (h < 5), 0, jnp.where((h >= 10) & (h < 16), 1, 2))
    a = a.at[B].set(jnp.stack([bess, pump_opt, ev, flex, cars]).astype(jnp.int32))
    return a


def noop(p, st, tf):
    return jnp.zeros((Z, H), jnp.int32)


POLICIES = {"bms_schedule": bms_schedule, "smart_rbc": smart_rbc, "noop": noop}
