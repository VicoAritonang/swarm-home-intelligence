"""TowerSwarm-Sim — functional JAX environment of an apartment tower (docs/21, docs/22).

API (same style as HomeSwarm-Sim)::

    obs, st = env.reset(key, p)
    obs, st, reward, done, info = env.step(key, st, actions, p)

* one agent slot per zone (units 0..199, public zones 200..254) + the building/plant agent (slot 255);
* ``actions`` int [Z, N_HEADS]; option 0 of every head is always valid; the safety shield is
  expressed as the action mask (``obs.mask``) and re-applied inside ``step`` (projection);
* 5-minute step, thermal sub-steps of 30 s, episode = ``p.episode_steps``.

Physics re-used from HomeSwarm-Sim: AC capacity/COP curves, psychrometrics, solar geometry, ERA5 weather.
New for the tower: resident population with trips through the building, lifts with queueing, CO₂/CO
mass balance with demand-controlled ventilation, presence lighting coverage model, rooftop PV, battery,
water transfer pumps + roof tank, pool filtration, EV charging, equipment faults, and occupant
dissatisfaction from **ComfortNet** (trained on the ASHRAE Global Thermal Comfort DB II).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from homeswarm.sim import solar
from homeswarm.sim import thermal as th
from homeswarm.tower import comfort, rbc
from homeswarm.tower import spec as S
from homeswarm.tower.types import MAP_FIELDS, TowerParams, TowerState

U, Z, H, O = S.MAX_UNITS, S.MAX_Z, S.N_HEADS, S.N_OPT
B = S.BUILDING_SLOT
DT_H = S.DT_S / 3600.0
N_SUB = 10
DT_SUB = S.DT_S / N_SUB
G_OBS, T_OBS, L_OBS, UO_OBS, BO_OBS, N_OBS = 22, S.N_AGENT_TYPES, 21, 6, 6, 4
OBS_DIM = G_OBS + T_OBS + L_OBS + UO_OBS + BO_OBS + N_OBS
WS_DIM = 16
AC_FAN_FRAC = 0.03
CO2_OUT = 420.0
CO2_GEN_M3S = 5.2e-6  # per person at 1.2 met
CO_PER_CAR_M3 = 0.0026
PAX_PER_RT = 3.0
_HOME, _SLEEP, _AWAY = S.RS["home"], S.RS["sleep"], S.RS["away"]
_AMENITY_ZONE = jnp.array([-1, -1, -1, 8, -1, 9, 11, 10, 4], jnp.int32)  # RES_STATES → podium slot (pub idx)
_SP = jnp.array(S.AC_SP)
_HOLD = jnp.array(S.LIGHT_HOLD_MIN)
_BESS = jnp.array(S.BESS_ACT)
_PUMP = jnp.array(S.PUMP_ACT)
_EVL = jnp.array(S.EV_LEVELS)
_CARS = jnp.array(S.ELEV_CARS)
_PRAYER = jnp.array(S.PRAYER_MIN, jnp.float32)


class Obs(NamedTuple):
    obs: jnp.ndarray  # [Z, OBS_DIM]
    mask: jnp.ndarray  # [Z, H, O]
    world: jnp.ndarray  # [Z, OBS_DIM + WS_DIM] critic input (mean-field: own obs + building aggregates)
    agent_mask: jnp.ndarray  # [Z]


class TimeFeat(NamedTuple):
    mod: jnp.ndarray
    hour: jnp.ndarray
    dow: jnp.ndarray
    weekend: jnp.ndarray
    doy: jnp.ndarray
    t_out: jnp.ndarray
    ghi: jnp.ndarray
    rh_out: jnp.ndarray
    t_fc1: jnp.ndarray
    ghi_fc1: jnp.ndarray
    t_fc3: jnp.ndarray
    ghi_fc3: jnp.ndarray
    is_wbp: jnp.ndarray
    price: jnp.ndarray
    t_out_mean: jnp.ndarray


def _interp(w, hf):
    h0 = jnp.clip(jnp.floor(hf).astype(jnp.int32), 0, w.shape[0] - 2)
    f = jnp.clip(hf - h0, 0.0, 1.0)
    return w[h0] * (1 - f) + w[h0 + 1] * f


def time_features(p: TowerParams, t) -> TimeFeat:
    m = t * 5
    mod = (m % 1440).astype(jnp.float32)
    day = m // 1440
    dow = (p.start_dow + day) % 7
    hf = m / 60.0
    now, f1, f3 = _interp(p.weather, hf), _interp(p.weather, hf + 1.0), _interp(p.weather, hf + 3.0)
    is_wbp = (mod >= S.WBP_START_MIN) & (mod < S.WBP_END_MIN)
    price = S.TARIFF_LWBP_IDR * jnp.where(is_wbp, p.k_wbp, 1.0)
    d0 = jnp.clip((day * 24).astype(jnp.int32), 0, p.weather.shape[0] - 24)
    t_mean = jax.lax.dynamic_slice(p.weather[:, 0], (d0,), (24,)).mean()
    return TimeFeat(mod, (mod // 60).astype(jnp.int32), dow, dow >= 5, p.day_of_year0 + day, now[0], now[1], now[2],
                    f1[0], f1[1], f3[0], f3[1], is_wbp, price, t_mean)


def _sev(p: TowerParams, st: TowerState, ftype: int):
    s = jnp.clip((st.t - p.fault_start) / jnp.maximum(p.fault_ramp, 1), 0.0, 1.0)
    return jnp.where((p.fault_type == ftype) & ~st.fault_fixed, s, 0.0)


def _water_shape(mod):
    h = mod / 60.0
    return 0.25 + 2.2 * jnp.exp(-0.5 * ((h - 6.5) / 1.0) ** 2) + 1.6 * jnp.exp(-0.5 * ((h - 19.0) / 1.5) ** 2)


class TowerEnv:
    def __init__(self, comfort_params=None, fallback_fn=None, use_comfortnet: bool = True):
        self.cp = comfort_params if comfort_params is not None else (comfort.load() if use_comfortnet else None)
        self.fallback = fallback_fn or rbc.smart_rbc
        self.n_agents = Z
        # temperature at which the population model is most comfortable (AC mode, seated, 28 °C outdoors);
        # residents' personal comfort = population model shifted by (t_pref − T_OPT)  (docs/22 §T1)
        grid = jnp.arange(20.0, 32.0, 0.25)
        self.t_opt = float(grid[jnp.argmin(comfort.p_dissat(self.cp, grid, 60.0, 0.1, 1.1, 0.5, 28.0, 1.0))])

    # ------------------------------------------------------------------ comfort
    def p_dissat(self, ta, rh, met, clo, vel, t_out_mean, ac_mode):
        return comfort.p_dissat(self.cp, ta, rh, vel, met, clo, t_out_mean, ac_mode, 1.0)

    # ------------------------------------------------------------------ reset
    def reset(self, key, p: TowerParams):
        ks = jax.random.split(key, 8)
        tf = time_features(p, jnp.int32(0))
        t0 = jnp.clip(tf.t_out + jax.random.uniform(ks[0], (Z,), minval=-1.0, maxval=1.5), 25.0, 31.0)
        t0 = jnp.where(p.ground_coupled, p.t_ground, t0)
        w0 = th.w_from(tf.t_out, tf.rh_out) * jnp.ones(Z)
        rstate = jnp.where(p.rmask, _SLEEP, _AWAY).astype(jnp.int32)
        night_on = (p.night_ac > 0.5) & p.rmask.any(-1)
        ac_on = jnp.zeros(Z, bool).at[:U].set(night_on)
        ac_sp = jnp.full(Z, 25.0).at[:U].set(p.t_pref)
        dep0 = (p.ev_dep_mu + 60.0 * jax.random.normal(ks[1], (S.MAX_EV,))) / 5.0
        arr0 = (p.ev_arr_mu + 60.0 * jax.random.normal(ks[2], (S.MAX_EV,))) / 5.0
        need0 = p.ev_need_mu * jax.random.uniform(ks[3], (S.MAX_EV,), minval=0.3, maxval=0.9)
        st = TowerState(
            t=jnp.int32(0), t_air=t0, t_mass=t0, w_hum=w0, co2=jnp.full(Z, 480.0), co=jnp.full(Z, 1.0),
            ac_on=ac_on, ac_sp=ac_sp, ac_comp=jnp.zeros(Z), light=jnp.full(Z, 3, jnp.int32),
            vent=jnp.ones(Z, jnp.int32), since_switch=jnp.full(Z, 60.0), n_switch_day=jnp.zeros(Z),
            rstate=rstate, unit_sp_res=p.t_pref, unit_res_on=night_on, dr_mode=jnp.zeros(U, jnp.int32),
            hold_until=jnp.zeros(U, jnp.int32), empty_min=jnp.zeros(U),
            people=jnp.zeros(Z), people_est=jnp.zeros(Z), presence=jnp.zeros(Z), t_sens=t0,
            habit=jnp.full((Z, 24), 0.2), lift_arr=jnp.zeros(Z),
            soc=0.5 * p.bess_kwh, tank=0.7 * p.tank_m3, pool_done=jnp.int32(0),
            ev_conn=p.ev_mask, ev_need=jnp.where(p.ev_mask, need0, 0.0),
            ev_dep=dep0.astype(jnp.int32), ev_arr=arr0.astype(jnp.int32), cars=p.n_cars, flex=jnp.int32(0),
            pump_on=jnp.int32(0), p_grid_kw=jnp.float32(0.0), peak_today=jnp.float32(0.0),
            map_val=jnp.zeros((Z, MAP_FIELDS)), map_age=jnp.zeros(Z), fault_fixed=jnp.zeros(Z, bool), key=ks[4],
        )
        people = self._occupancy(p, st, tf, jnp.zeros(Z), jnp.float32(0.0))[0]
        st = st._replace(people=people, people_est=people, presence=(people > 0.05).astype(jnp.float32))
        return self.get_obs(p, st), st

    # ------------------------------------------------------------------ residents & people
    def _occupancy(self, p, st, tf, transit_pm, visitors_lobby):
        """Average people per zone this step from resident states, transit person-minutes, visitors, events."""
        rs = jnp.where(p.rmask, st.rstate, _AWAY)
        in_unit = ((rs == _HOME) | (rs == _SLEEP)).sum(-1).astype(jnp.float32)
        people = jnp.zeros(Z).at[:U].set(in_unit)
        slot = _AMENITY_ZONE[rs]
        cnt = jnp.zeros(Z).at[jnp.where(slot >= 0, U + slot, Z)].add(1.0, mode="drop")
        people = people + cnt
        ev_on = (st.t >= p.event_start) & (st.t < p.event_end) & (p.event_start >= 0)
        hall_n = (ev_on * p.event_n).sum()
        people = people.at[U + 7].add(hall_n)
        people = people.at[U + 4].add(visitors_lobby)
        people = people + transit_pm / 5.0
        return people * p.zmask, hall_n

    def _residents(self, key, p, st, tf):
        k1, k2, k3 = jax.random.split(key, 3)
        wk = tf.weekend.astype(jnp.int32)
        ro = p.r_out[p.persona, tf.hour, wk]  # [U, R, S]
        near = (jnp.abs(tf.mod - _PRAYER) < 12.0).any()
        ro = ro.at[..., S.RS["musholla"]].set(3.0 * p.religious * near)
        po = 1.0 - jnp.exp(-ro * DT_H)
        po = po.at[..., _HOME].set(0.0)
        tot = po.sum(-1, keepdims=True)
        po = po * jnp.minimum(1.0, 0.9 / jnp.maximum(tot, 1e-6))
        cum = jnp.cumsum(po, -1)
        u1 = jax.random.uniform(k1, st.rstate.shape)
        choice = jnp.argmax(u1[..., None] < cum, -1)
        from_home = jnp.where(u1 < cum[..., -1], choice, _HOME)
        rb = jnp.take_along_axis(p.r_back[p.persona, tf.hour, wk], st.rstate[..., None], -1)[..., 0]
        back = jax.random.uniform(k2, st.rstate.shape) < 1.0 - jnp.exp(-rb * DT_H)
        other = jnp.where(back, _HOME, st.rstate)
        new = jnp.where(st.rstate == _HOME, from_home, other)
        new = jnp.where(p.rmask, new, _AWAY).astype(jnp.int32)
        # trips through the building (home ↔ anything except sleep)
        old_in = (st.rstate == _HOME) | (st.rstate == _SLEEP)
        new_in = (new == _HOME) | (new == _SLEEP)
        trip = (old_in != new_in) & p.rmask  # left or entered the unit
        out_bld = trip & ((st.rstate == _AWAY) | (new == _AWAY))
        car = out_bld & p.has_car
        n_trip_u = trip.sum(-1).astype(jnp.float32)
        n_out_u = (out_bld & ~p.has_car).sum(-1).astype(jnp.float32)
        n_car_u = car.sum(-1).astype(jnp.float32)
        return new, n_trip_u, n_out_u, n_car_u, k3

    # ------------------------------------------------------------------ action mask (= safety shield)
    def action_mask(self, p, st, tf):
        opt = jnp.arange(O)
        m = jnp.zeros((Z, H, O), bool).at[:, :, 0].set(True)
        is_pub = (jnp.arange(Z) >= U) & p.amask & p.zmask
        is_unit = (jnp.arange(Z) < U) & p.amask & p.zmask
        # public zones
        h0 = jnp.where(p.has_ac[:, None], opt[None, :] < 7, opt[None, :] == 0)
        h1 = (opt[None, :] < 6) & ~(p.egress[:, None] & (opt[None, :] == 0))  # egress: never fully dark
        h2 = jnp.where((st.co > 30.0)[:, None], opt[None, :] == 2, opt[None, :] < 3)  # CO shield
        pub = m.at[:, 0, :].set(h0).at[:, 1, :].set(h1).at[:, 2, :].set(h2)
        # units (demand-flex programme)
        occ = st.people[:U] > 0.5
        res_on = st.unit_res_on
        hold = st.t < st.hold_until
        valid_u = jnp.stack([
            jnp.ones(U, bool), res_on & occ, res_on & occ, res_on & occ, res_on & ~occ, ~res_on & ~occ,
            jnp.zeros(U, bool)], -1) & ~(hold[:, None] & (opt[None, :] > 0))
        valid_u = valid_u.at[:, 0].set(True)
        unit = jnp.zeros((U, H, O), bool).at[:, :, 0].set(True).at[:, 0, :].set(valid_u)
        # building agent
        soc_f = st.soc / jnp.maximum(p.bess_kwh, 1e-3)
        charge, dis = (opt == 1) | (opt == 2), (opt == 3) | (opt == 4)
        bess = (opt < 5) & jnp.where(charge, soc_f < 0.95, True) & jnp.where(dis, soc_f > 0.12, True)
        bess = bess & ((p.bess_kwh > 1.0) | (opt == 0))
        tank_f = st.tank / p.tank_m3
        pump_tr = jnp.array([a[0] for a in S.PUMP_ACT] + [9])
        pool_pp = jnp.array([a[1] for a in S.PUMP_ACT] + [9])
        steps_left = S.STEPS_PER_DAY - (tf.mod / 5).astype(jnp.int32)
        must_pool = (p.pool_steps_req - st.pool_done) >= steps_left - 1
        pump = (opt < 6)
        pump = pump & jnp.where(tank_f < 0.2, pump_tr >= 1, True) & jnp.where(tank_f > 0.97, pump_tr == 0, True)
        pump = pump & jnp.where(must_pool, pool_pp == 1, True)
        pump = pump & jnp.where(st.pool_done >= p.pool_steps_req, pool_pp == 0, True)
        slack_h = (st.ev_dep - st.t) * DT_H
        must_ev = (st.ev_conn & (st.ev_need > 0.9 * jnp.maximum(slack_h, 0.0) * p.ev_kw)).any()
        ev = (opt < 5) & jnp.where(must_ev, opt == 4, True)
        bld = jnp.stack([bess, pump, ev, opt < S.FLEX_LEVELS, opt < 3], 0)
        bld = bld.at[:, 0].set(bld[:, 0] | ~bld.any(-1))  # never leave a head without a valid option
        m = jnp.where(is_pub[:, None, None], pub, m)
        m = m.at[:U].set(jnp.where(is_unit[:U, None, None], unit, m[:U]))
        m = m.at[B].set(bld)
        return m

    # ------------------------------------------------------------------ observation
    def get_obs(self, p: TowerParams, st: TowerState) -> Obs:
        tf = time_features(p, st.t)
        zr = jnp.arange(Z)
        n_ev = jnp.maximum(p.ev_mask.sum(), 1)
        to_wbp = jnp.where(tf.is_wbp, 0.0, ((S.WBP_START_MIN - tf.mod) % 1440) / 300.0)
        glob = jnp.stack([
            jnp.sin(2 * jnp.pi * tf.mod / 1440), jnp.cos(2 * jnp.pi * tf.mod / 1440), tf.weekend.astype(jnp.float32),
            (tf.t_out - 28) / 5, tf.ghi / 1000, (tf.rh_out - 70) / 20, (tf.t_fc1 - 28) / 5, tf.ghi_fc1 / 1000,
            tf.price / S.TARIFF_LWBP_IDR - 1, tf.is_wbp.astype(jnp.float32), jnp.minimum(to_wbp, 1.0),
            st.p_grid_kw / p.contract_kw, self._pv_kw(p, tf) / jnp.maximum(p.pv_kwp, 1.0),
            st.soc / jnp.maximum(p.bess_kwh, 1.0), st.tank / p.tank_m3, st.flex / 2.0,
            (st.ev_need * st.ev_conn).sum() / (20.0 * n_ev), st.pool_done / p.pool_steps_req, st.cars / 4.0,
            st.peak_today / p.contract_kw, (tf.t_fc3 - 28) / 5, tf.ghi_fc3 / 1000,
        ])
        atype = jnp.where(zr == B, S.N_ZT, p.ztype)
        onehot = jax.nn.one_hot(atype, S.N_AGENT_TYPES)
        # local
        ev_on = (st.t >= p.event_start) & (st.t < p.event_end) & (p.event_start >= 0)
        to_ev = jnp.where((p.event_start >= st.t) & (p.event_start >= 0), (p.event_start - st.t) * 5.0, 1e4).min()
        is_hall = zr == U + 7
        habit_next = st.habit[zr, (tf.hour + (tf.mod % 60 >= 30)) % 24]
        rh = th.rh_from(st.t_air, st.w_hum)
        lux = self._lux_measured(p, st, tf)
        pd_est = self.p_dissat(st.t_sens, rh, p.met, 0.5, 0.1, tf.t_out_mean, p.has_ac.astype(jnp.float32))
        lift_n = jnp.where(p.floor_ll >= 0, st.lift_arr[jnp.maximum(p.floor_ll, 0)], 0.0)
        local = jnp.stack([
            (st.t_sens - 25) / 3, (rh - 60) / 20, (st.co2 - 600) / 400, st.co / 30,
            jnp.clip(lux / jnp.maximum(p.lux_target, 1.0), 0, 3), jnp.log1p(st.people_est) / 3, st.presence,
            jnp.log1p(habit_next) / 3, is_hall * ev_on.any(), is_hall * jnp.clip(1 - to_ev / 180, 0, 1),
            is_hall * jnp.log1p((p.event_n * (ev_on | ((p.event_start - st.t) < 36) & (p.event_start >= st.t))).max()) / 5,
            pd_est, jnp.log(p.area) / 6, p.has_ac.astype(jnp.float32), p.floor / 20.0, st.ac_on.astype(jnp.float32),
            (st.ac_sp - 25) / 3, st.light / 5.0, st.vent / 2.0, jnp.log1p(lift_n) / 2,
            jnp.minimum(st.since_switch / 60.0, 2.0),
        ], -1)
        # unit block
        rs = st.rstate
        uo = jnp.stack([
            ((rs == _HOME) & p.rmask).sum(-1) / 4.0, ((rs == _SLEEP) & p.rmask).sum(-1) / 4.0,
            st.unit_res_on.astype(jnp.float32), (st.unit_sp_res - 24) / 3, (st.t < st.hold_until).astype(jnp.float32),
            jnp.minimum(st.empty_min / 240.0, 1.0)], -1)
        uo = jnp.zeros((Z, UO_OBS)).at[:U].set(uo * p.has_unit_sensor[:, None])
        # building block
        slack = jnp.where(st.ev_conn, (st.ev_dep - st.t) * DT_H, 24.0).min() / 12.0
        bo = jnp.zeros((Z, BO_OBS)).at[B].set(jnp.stack([
            (st.ev_conn & p.ev_mask).sum() / n_ev, jnp.clip(slack, -1, 2),
            jnp.maximum(p.pool_steps_req - st.pool_done, 0) / p.pool_steps_req,
            jnp.log1p(st.lift_arr.sum()) / 4, self._pv_kw(p, tf, ghi=tf.ghi_fc1) / jnp.maximum(p.pv_kwp, 1),
            tf.t_out_mean / 30]))
        # neighbours via the stigmergic map (stale values decay to the zone's own reading)
        nb = p.nb_idx
        valid = (nb >= 0) & p.zmask[jnp.maximum(nb, 0)]
        mv = st.map_val[jnp.maximum(nb, 0)]
        wgt = valid * jnp.exp(-st.map_age[jnp.maximum(nb, 0)] / 12.0)
        den = jnp.maximum(wgt.sum(-1), 1e-6)
        nb_t = jnp.where(wgt.sum(-1) > 0, (mv[..., 0] * wgt).sum(-1) / den, st.t_sens)
        nb_p = (mv[..., 1] * wgt).sum(-1) / den
        ll_p = jnp.where(p.floor_ll >= 0, st.people_est[jnp.maximum(p.floor_ll, 0)], 0.0)
        bld_pd = (st.map_val[:, 2] * st.map_val[:, 1]).sum() / jnp.maximum(st.map_val[:, 1].sum(), 1.0)
        neigh = jnp.stack([(nb_t - 25) / 3, jnp.log1p(nb_p) / 3, jnp.log1p(ll_p) / 2, bld_pd * jnp.ones(Z)], -1)
        obs = jnp.concatenate([jnp.broadcast_to(glob, (Z, G_OBS)), onehot, local, uo, bo, neigh], -1)
        obs = obs * p.amask[:, None]
        mask = self.action_mask(p, st, tf)
        world = jnp.concatenate([obs, jnp.broadcast_to(self._world(p, st, tf), (Z, WS_DIM))], -1)
        return Obs(obs, mask, world, p.amask)

    def _world(self, p, st, tf):
        rh = th.rh_from(st.t_air, st.w_hum)
        pdz = self.p_dissat(st.t_air, rh, p.met, 0.5, 0.1, tf.t_out_mean, p.has_ac.astype(jnp.float32))
        n = (st.people * p.zmask).sum()
        return jnp.stack([
            st.p_grid_kw / p.contract_kw, st.p_grid_kw * tf.price / 5e5, n / 500, (pdz * st.people).sum() / jnp.maximum(n, 1),
            ((st.co2 > 1000) * st.people).sum() / 50, (st.t_air * p.zmask).sum() / p.zmask.sum() / 30,
            (tf.t_out - 28) / 5, tf.price / S.TARIFF_LWBP_IDR - 1, st.soc / jnp.maximum(p.bess_kwh, 1),
            st.tank / p.tank_m3, (st.ev_need * st.ev_conn).sum() / 200, st.pool_done / p.pool_steps_req,
            tf.is_wbp.astype(jnp.float32), jnp.sin(2 * jnp.pi * tf.mod / 1440), jnp.cos(2 * jnp.pi * tf.mod / 1440),
            st.peak_today / p.contract_kw])

    # ------------------------------------------------------------------ light helpers
    def _daylight(self, p, tf):
        i_vert = solar.vertical_irradiance(tf.ghi, tf.doy, tf.mod / 60.0, p.latitude, p.longitude)
        return (p.k_dl[:, None] * i_vert[p.win_orient] * p.win_area / p.area[:, None]).sum(-1) * 0.6

    def _lux_measured(self, p, st, tf):
        lvl = jnp.array([0.0, S.STANDBY_LEVEL, 1.0, 1.0, 0.5, 1.0])[st.light]
        lvl = jnp.where((st.light == 2) | (st.light == 3), jnp.where(st.presence > 0.5, 1.0, S.STANDBY_LEVEL), lvl)
        return self._daylight(p, tf) + p.lux_full * lvl * (1 - 0.6 * _sev(p, st, 5))

    def _pv_kw(self, p, tf, ghi=None):
        g = tf.ghi if ghi is None else ghi
        t_cell = tf.t_out + 25.0 * g / 800.0
        return p.pv_kwp * g / 1000.0 * 0.8 * (1.0 - 0.004 * (t_cell - 25.0))

    # ------------------------------------------------------------------ step
    def step(self, key, st: TowerState, actions, p: TowerParams):
        ks = jax.random.split(key, 12)
        tf = time_features(p, st.t)
        zr = jnp.arange(Z)
        # ---- 0. decentralised execution: agents on a crashed edge peer fall back to the local reflex
        crashed = (p.crash_peer >= 0) & (st.t >= p.crash_sched[0]) & (st.t < p.crash_sched[1])
        down = crashed & (p.peer == p.crash_peer)
        acts = jnp.where(down[:, None], self.fallback(p, st, tf), actions.astype(jnp.int32))
        # ---- 1. shield projection (invalid → option 0 / nearest safe)
        mask = self.action_mask(p, st, tf)
        valid = jnp.take_along_axis(mask, acts[..., None], -1)[..., 0]
        first_valid = jnp.argmax(mask, -1)
        acts = jnp.where(valid, acts, first_valid)
        n_shield = (~valid & p.amask[:, None]).sum()
        pub = (zr >= U) & p.zmask
        a_ac, a_li, a_ve = acts[:, 0], acts[:, 1], acts[:, 2]
        # ---- 2. residents move; occupancy; lifts
        rnew, n_trip_u, n_out_u, n_car_u, kres = self._residents(ks[0], p, st, tf)
        floor_ll_u, floor_corr_u = p.floor_ll[:U], p.floor_corr[:U]
        trips_ll = jnp.zeros(Z).at[floor_ll_u].add(n_trip_u * p.zmask[:U])
        trips_total = n_trip_u.sum()
        courier = jax.random.poisson(ks[1], p.courier_rate[tf.hour] * p.zmask[:U].sum() / 100.0 * DT_H).astype(jnp.float32)
        ev_start = ((st.t == p.event_start) | (st.t == p.event_end)) & (p.event_start >= 0)
        crowd_in = (ev_start * p.event_n).sum()
        lam = (trips_total + 0.3 * courier) / 5.0  # lift journeys per minute
        cars = _CARS[acts[B, 4]]
        n_fl = jnp.maximum(p.floor.max(), 2).astype(jnp.float32)
        t_rt = 50.0 + 4.0 * n_fl
        rho = jnp.minimum(lam * t_rt / (60.0 * cars * PAX_PER_RT), 0.95)  # M/M/c-like, ≈3 passengers per round trip
        wait_s = t_rt / (2.0 * cars) * (1.0 + rho**2 / (1.0 - rho))
        wait_ph = (trips_total + 0.3 * courier) * wait_s / 3600.0
        transit = jnp.zeros(Z)
        transit = transit.at[floor_corr_u].add(0.7 * n_trip_u * p.zmask[:U])
        transit = transit.at[floor_ll_u].add((wait_s / 60.0 + 0.3) * n_trip_u * p.zmask[:U])
        transit = transit.at[U + 4].add(2.0 * n_out_u.sum() + 2.0 * crowd_in)
        transit = transit.at[U + 5].add((wait_s / 60.0 + 0.3) * (n_out_u.sum() + 0.3 * courier))
        bz = U + (jnp.arange(U) % 4)  # residents' parking bays spread over the 4 basement zones
        transit = transit.at[bz].add(1.5 * n_car_u * p.zmask[:U])
        transit = transit * p.zmask
        st_r = st._replace(rstate=rnew)
        people, hall_n = self._occupancy(p, st_r, tf, transit, courier * 6.0 / 5.0)
        car_moves = jnp.zeros(Z).at[bz].add(n_car_u * p.zmask[:U])
        car_moves = car_moves + jnp.where((zr >= U) & (zr < U + 4), 0.25 * (courier + crowd_in / 3.0), 0.0)
        # ---- 3. unit AC: resident behaviour + demand-flex agent
        n_awake = ((rnew == _HOME) & p.rmask).sum(-1)
        n_sleep = ((rnew == _SLEEP) & p.rmask).sum(-1)
        occ = (n_awake + n_sleep) > 0
        was_occ = st.people[:U] > 0.5
        t_u = st.t_air[:U]
        k_on, k_off, k_leave, k_ov = jax.random.split(ks[2], 4)
        r_on = st.unit_res_on
        hot = t_u > p.t_pref + p.ac_tol
        r_on = jnp.where((n_awake > 0) & ~r_on & hot & (jax.random.uniform(k_on, (U,)) < 0.6), True, r_on)
        r_on = jnp.where((n_awake > 0) & r_on & (t_u < p.t_pref - 2.0) & (jax.random.uniform(k_off, (U,)) < 0.2), False, r_on)
        r_on = jnp.where((n_awake == 0) & (n_sleep > 0), p.night_ac > 0.5, r_on)
        just_left = was_occ & ~occ
        r_on = jnp.where(just_left, r_on & (jax.random.uniform(k_leave, (U,)) < p.leave_on), r_on)
        r_on = r_on & p.zmask[:U]
        dr = jnp.where(p.opt_in & (st.t >= st.hold_until), a_ac[:U], 0)
        sp_res = p.t_pref
        eff_on = jnp.where(dr == 4, False, jnp.where(dr == 5, True, r_on))
        eff_sp = sp_res + jnp.array([0.0, 1.0, 2.0, -1.0, 0.0, 0.0, 0.0])[dr]
        # ---- 4. public actuators (+ faults)
        stuck = _sev(p, st, 4) > 0.3
        vent = jnp.where(pub, jnp.where(stuck, st.vent, a_ve), 1)
        pub_on = a_ac > 0
        ac_on = jnp.where(zr < U, jnp.zeros(Z, bool).at[:U].set(eff_on), pub & p.has_ac & pub_on)
        ac_sp = jnp.where(zr < U, jnp.zeros(Z).at[:U].set(eff_sp), _SP[jnp.maximum(a_ac - 1, 0)])
        light = jnp.where(pub, a_li, 0)
        switched = (light != st.light) | (ac_on != st.ac_on) | (vent != st.vent) | ((jnp.abs(ac_sp - st.ac_sp) > 0.1) & ac_on)
        switched = jnp.where(zr < U, jnp.zeros(Z, bool).at[:U].set(dr != st.dr_mode), switched & pub)
        # ---- 5. lighting coverage model
        lam_arr = people / jnp.maximum(p.dwell, 0.1)
        cover = 1.0 - jnp.exp(-lam_arr * (p.dwell + _HOLD[light]))
        presence_mode = (light == 2) | (light == 3)
        standby = jnp.where(p.egress, S.STANDBY_LEVEL, 0.0)
        miss = jnp.where(p.pir_only, p.still * jnp.where(light == 2, 0.25, 0.08), 0.01)
        lvl_fixed = jnp.array([0.0, S.STANDBY_LEVEL, 0.0, 0.0, 0.5, 1.0])[light]
        lvl_avg = jnp.where(presence_mode, cover * (1 - miss) + (1 - cover * (1 - miss)) * standby, lvl_fixed)
        lamp_fault = 1.0 - 0.6 * _sev(p, st, 5)
        lamp_kw = p.lamp_w * lvl_avg * lamp_fault / 1000.0 * pub
        dl = self._daylight(p, tf)
        tgt = 0.7 * p.lux_target
        def deficit(lv):
            lux = dl + p.lux_full * lv * lamp_fault
            return jnp.clip((tgt - lux) / jnp.maximum(tgt, 1.0), 0.0, 1.0)
        vis_frac = jnp.where(presence_mode, (1 - miss) * deficit(1.0) + miss * deficit(standby), deficit(lvl_fixed))
        vis_ph = people * vis_frac * DT_H * pub
        # ---- 6. ventilation, CO2, CO
        ach_oa = jnp.take_along_axis(p.vent_ach, vent[:, None], -1)[:, 0] * pub
        q_oa = ach_oa * p.vol / 3600.0
        q_tot = q_oa + p.infil_ach * p.vol / 3600.0
        lvl_frac = ach_oa / jnp.maximum(p.vent_ach[:, 2], 1e-3)
        fan_kw = p.sfp_kw * p.vent_qmax * lvl_frac**2.5 * pub
        decay = jnp.exp(-q_tot * S.DT_S / p.vol)
        co2_ss = CO2_OUT + CO2_GEN_M3S * people * p.met / 1.2 * 1e6 / jnp.maximum(q_tot, 1e-4)
        co2 = co2_ss + (st.co2 - co2_ss) * decay
        co_ss = 0.5 + CO_PER_CAR_M3 * car_moves / S.DT_S * 1e6 / jnp.maximum(q_tot, 1e-4)
        co = jnp.where(p.ground_coupled, co_ss + (st.co - co_ss) * decay, 0.5)
        # ---- 7. thermal (2R2C per zone, AC with internal thermostat)
        sev1, sev2 = _sev(p, st, 1), _sev(p, st, 2)
        cap_nom = p.ac_cap_w * (1 - 0.35 * sev1) * (1 - 0.5 * sev2)
        cop_nom = p.ac_cop * (1 - 0.3 * sev2)
        n_aw_z = jnp.zeros(Z).at[:U].set(n_awake.astype(jnp.float32))
        n_sl_z = jnp.zeros(Z).at[:U].set(n_sleep.astype(jnp.float32))
        unit_plug_kw = jnp.where(zr < U, 0.06 + 0.15 * n_aw_z + 0.04 * n_sl_z, 0.0) * p.zmask
        q_int = (75.0 * people * p.met / 1.2 + 900.0 * lamp_kw + 1000.0 * unit_plug_kw) * p.zmask
        q_lat = 45.0 * people * p.zmask
        i_vert = solar.vertical_irradiance(tf.ghi, tf.doy, tf.mod / 60.0, p.latitude, p.longitude)
        curtain = jnp.where(zr < U, 0.5, 0.0)
        q_sol = (p.win_area * p.shgc[:, None] * i_vert[p.win_orient]).sum(-1) * (1 - 0.6 * curtain) * p.zmask
        t_ext = jnp.where(p.ground_coupled, p.t_ground, tf.t_out)
        ua_ext = p.ua_ao + 1206.0 * q_oa  # ρ·cp of outdoor air brought in by ventilation
        w_out = th.w_from(tf.t_out, tf.rh_out)
        m_air = 1.2 * p.vol
        m_flow = 1.2 * q_tot
        ta, tm, w, u = st.t_air, st.t_mass, st.w_hum, st.ac_comp
        e_ac_j = jnp.zeros(Z)
        for _ in range(N_SUB):
            t_ = ta
            bang = jnp.where(t_ > ac_sp + th.HYST_C, 1.0, jnp.where(t_ < ac_sp - th.HYST_C, 0.0, u))
            inv = jnp.where(t_ < ac_sp - th.HYST_C, 0.0, jnp.clip(0.3 + 0.5 * (t_ - ac_sp + th.HYST_C), 0.3, 1.0))
            u = jnp.where(ac_on, jnp.where(p.ac_inverter, inv, bang), 0.0)
            q_tot_ac = th.ac_capacity(cap_nom, tf.t_out) * u
            cop = th.ac_cop(cop_nom, tf.t_out, ta)
            p_el = jnp.where(ac_on, q_tot_ac / cop + AC_FAN_FRAC * p.ac_cap_w * (1 + 0.15 * sev1), 0.0)
            q_sens = q_tot_ac * (1 - th.AC_LATENT_FRAC)
            q_lat_ac = q_tot_ac * th.AC_LATENT_FRAC
            q_adj = jnp.zeros(Z).at[p.edge_i].add(p.edge_ua * (ta[p.edge_j] - ta[p.edge_i]))
            q_adj = q_adj.at[p.edge_j].add(p.edge_ua * (ta[p.edge_i] - ta[p.edge_j]))
            q_am = p.ua_am * (tm - ta)
            d_ta = (q_am + ua_ext * (t_ext - ta) + q_adj + 0.5 * q_sol + q_int - q_sens) / p.c_air
            d_tm = (-q_am + 0.5 * q_sol) / p.c_mass
            ta = jnp.where(p.zmask, ta + DT_SUB * d_ta, ta)
            tm = jnp.where(p.zmask, tm + DT_SUB * d_tm, tm)
            dw = (m_flow * (w_out - w) + (q_lat - q_lat_ac) / th.H_FG) / m_air
            w = jnp.where(p.zmask, jnp.clip(w + DT_SUB * dw, 0.004, 0.03), w)
            e_ac_j = e_ac_j + p_el * DT_SUB
        ac_kw = e_ac_j / S.DT_S / 1000.0 * p.zmask
        rh = th.rh_from(ta, w)
        # ---- 8. comfort (ComfortNet) — awake & sleeping occupants
        vel = jnp.where(p.ztype == S.TZ["gym"], 0.4, 0.1)
        ac_mode = p.has_ac.astype(jnp.float32)
        shift = jnp.zeros(Z).at[:U].set(self.t_opt - p.t_pref)  # personal preference of the unit's residents
        pd_awake = self.p_dissat(ta + shift, rh, p.met, 0.5, vel, tf.t_out_mean, ac_mode)
        pd_sleep = self.p_dissat(ta + shift - 1.0, rh, 0.9, 0.9, vel, tf.t_out_mean, ac_mode)  # sleep: low met, blanket
        awake_people = jnp.where(zr < U, n_aw_z, people)
        dissat_pm = (awake_people * pd_awake + n_sl_z * pd_sleep) * 5.0 * p.zmask
        iaq_ph = people * (co2 > 1000.0) * DT_H * pub
        # ---- 9. overrides of demand-flex actions
        pd_u = pd_awake[:U]
        ov = (dr >= 1) & (dr <= 3) & (n_awake > 0) & (jax.random.uniform(k_ov, (U,)) < 0.5 * pd_u)
        hold_until = jnp.where(ov, st.t + 24, st.hold_until)
        ac_on = ac_on.at[:U].set(jnp.where(ov, r_on, ac_on[:U]))
        ac_sp = ac_sp.at[:U].set(jnp.where(ov, sp_res, ac_sp[:U]))
        dr = jnp.where(ov, 0, dr)
        # ---- 10. plant: PV, water, pool, EV, lifts, BESS
        pv_kw = self._pv_kw(p, tf)
        n_tr, pool_on = _PUMP[acts[B, 1], 0], _PUMP[acts[B, 1], 1]
        use_m3 = n_awake.sum() * p.water_lpm * _water_shape(tf.mod) * 5.0 / 1000.0
        tank = jnp.clip(st.tank + n_tr * p.pump_m3_step - use_m3, 0.0, p.tank_m3)
        pump_kw = n_tr * p.pump_kw + pool_on * p.pool_kw
        new_day = tf.mod + 5 >= 1440
        pool_done = st.pool_done + pool_on
        pool_missing_h = jnp.where(new_day, jnp.maximum(p.pool_steps_req - pool_done, 0) * DT_H, 0.0)
        pool_done = jnp.where(new_day, 0, pool_done)
        ev_lvl = _EVL[acts[B, 2]]
        slack_h = (st.ev_dep - st.t) * DT_H
        force = st.ev_need > 0.9 * jnp.maximum(slack_h, 0.0) * p.ev_kw
        rate = jnp.where(force, 1.0, ev_lvl) * p.ev_kw * st.ev_conn
        e_ev = jnp.minimum(rate * DT_H, st.ev_need)
        ev_need = st.ev_need - e_ev
        ev_kw = e_ev / DT_H
        departing = st.ev_conn & (st.t >= st.ev_dep)
        ev_unmet = (ev_need * departing).sum()
        arriving = ~st.ev_conn & (st.t >= st.ev_arr) & p.ev_mask
        k_ev1, k_ev2, k_ev3 = jax.random.split(ks[3], 3)
        day_steps = S.STEPS_PER_DAY
        new_need = p.ev_need_mu * jax.random.uniform(k_ev1, (S.MAX_EV,), minval=0.6, maxval=1.4)
        next_dep = (st.ev_arr // day_steps + 1) * day_steps + ((p.ev_dep_mu + 40 * jax.random.normal(k_ev2, (S.MAX_EV,))) / 5).astype(jnp.int32)
        next_arr = (st.ev_dep // day_steps) * day_steps + ((p.ev_arr_mu + 60 * jax.random.normal(k_ev3, (S.MAX_EV,))) / 5).astype(jnp.int32)
        next_arr = jnp.where(next_arr <= st.t, next_arr + day_steps, next_arr)
        ev_conn = (st.ev_conn & ~departing) | arriving
        ev_need = jnp.where(departing, 0.0, jnp.where(arriving, new_need, ev_need))
        ev_dep = jnp.where(arriving, next_dep, st.ev_dep)
        ev_arr = jnp.where(departing, next_arr, st.ev_arr)
        elev_kw = cars * p.elev_standby_kw + (p.n_cars - cars) * 0.2 + (trips_total + 0.3 * courier) * p.elev_trip_kwh / DT_H
        load_kw = (ac_kw.sum() + lamp_kw.sum() + fan_kw.sum() + unit_plug_kw.sum() + p.base_kw + pump_kw + ev_kw.sum()
                   + elev_kw)
        b_frac = _BESS[acts[B, 0]]
        soc = st.soc
        ch_kw = jnp.clip(b_frac, 0, 1) * p.bess_kw
        ch_kw = jnp.minimum(ch_kw, (0.95 * p.bess_kwh - soc) / (0.95 * DT_H))
        dis_kw = jnp.clip(-b_frac, 0, 1) * p.bess_kw
        dis_kw = jnp.minimum(jnp.minimum(dis_kw, (soc - 0.1 * p.bess_kwh) * 0.95 / DT_H), jnp.maximum(load_kw - pv_kw, 0.0))
        ch_kw, dis_kw = jnp.maximum(ch_kw, 0.0), jnp.maximum(dis_kw, 0.0)
        soc = soc + (ch_kw * 0.95 - dis_kw / 0.95) * DT_H
        net = load_kw + ch_kw - pv_kw - dis_kw
        p_grid = jnp.maximum(net, 0.0)
        curtailed = jnp.maximum(-net, 0.0)
        cost = p_grid * DT_H * tf.price
        over_kw = jnp.maximum(p_grid - p.contract_kw, 0.0)
        peak_today = jnp.where(tf.mod == 0, p_grid, jnp.maximum(st.peak_today, p_grid))
        # ---- 11. rewards (monetised, Rp → reward / 1000)
        L = S.LAMBDA
        zone_kw = ac_kw + lamp_kw + fan_kw
        zone_cost = zone_kw * DT_H * tf.price
        dissat_ph = dissat_pm / 60.0
        pen = (zone_cost + L["dissat_ph"] * dissat_ph + L["iaq_ph"] * iaq_ph + L["visual_ph"] * vis_ph
               + L["switch"] * switched)
        pen = pen.at[:U].add(L["override"] * ov)
        uncontrolled_kw = unit_plug_kw.sum() + p.base_kw
        bld_cost = cost - zone_cost.sum() - uncontrolled_kw * DT_H * tf.price
        tank_pen = (tank < 0.15 * p.tank_m3) * L["tank"]
        bld_pen = (bld_cost + L["wait_ph"] * wait_ph + L["ev_kwh"] * ev_unmet + L["pool_h"] * pool_missing_h + tank_pen
                   + L["bess_kwh"] * (ch_kw + dis_kw) * DT_H)
        pen = pen.at[B].set(bld_pen)
        r_local = -pen / S.REWARD_SCALE * p.amask
        n_ag = jnp.maximum(p.amask.sum(), 1)
        r_team = -L["peak_kw"] * over_kw / S.REWARD_SCALE / n_ag  # shared; sums to the true peak cost
        reward = (p.alpha * r_local + (1 - p.alpha) * r_local.sum() / n_ag + r_team) * p.amask
        # ---- 12. sensing, map, bookkeeping
        k_s1, k_s2, k_s3 = jax.random.split(ks[4], 3)
        noise = jax.random.normal(k_s1, (Z,))
        people_est = jnp.where(p.has_counter, people * (1 + 0.05 * noise), 0.0)
        pres = 1.0 - jnp.exp(-people * jnp.where(zr < U, 3.0, 2.0))
        pres_meas = (jax.random.uniform(k_s2, (Z,)) < pres).astype(jnp.float32)
        people_est = jnp.where(p.has_counter, jnp.maximum(people_est, 0.0), pres_meas * jnp.maximum(people, 1.0) * 0.8)
        drift = 3.0 * _sev(p, st, 3) * p.fault_sign
        t_sens = ta + drift + 0.1 * noise
        habit = st.habit.at[zr, tf.hour].set(0.9 * st.habit[zr, tf.hour] + 0.1 * people_est)
        lift_arr = trips_ll
        delivered = jax.random.uniform(k_s3, (Z,)) >= p.p_loss
        fields = jnp.stack([t_sens, people_est, pd_awake, ac_on.astype(jnp.float32)], -1)
        map_val = jnp.where(delivered[:, None], fields, st.map_val)
        map_age = jnp.where(delivered, 0.0, st.map_age + 1)
        empty_min = jnp.where(occ, 0.0, st.empty_min + 5.0)
        since = jnp.where(switched, 0.0, st.since_switch + 5.0)
        flex = acts[B, 3]
        st2 = st._replace(
            t=st.t + 1, t_air=ta, t_mass=tm, w_hum=w, co2=co2, co=co, ac_on=ac_on, ac_sp=ac_sp, ac_comp=u,
            light=light, vent=vent, since_switch=since,
            n_switch_day=jnp.where(new_day, 0.0, st.n_switch_day + switched), rstate=rnew, unit_sp_res=sp_res,
            unit_res_on=r_on, dr_mode=dr, hold_until=hold_until, empty_min=empty_min, people=people,
            people_est=people_est, presence=jnp.where(zr < U, jnp.zeros(Z).at[:U].set(occ * 1.0), pres_meas),
            t_sens=t_sens, habit=habit, lift_arr=lift_arr, soc=soc, tank=tank, pool_done=pool_done,
            ev_conn=ev_conn, ev_need=ev_need, ev_dep=ev_dep, ev_arr=ev_arr, cars=cars, flex=flex, pump_on=n_tr,
            p_grid_kw=p_grid, peak_today=peak_today, map_val=map_val, map_age=map_age, key=kres,
        )
        done = st2.t >= p.episode_steps
        info = {
            "cost": cost, "kwh": p_grid * DT_H, "p_grid": p_grid, "load_kw": load_kw, "pv_kw": pv_kw,
            "curtailed_kwh": curtailed * DT_H, "dissat_ph": dissat_ph.sum(), "iaq_ph": iaq_ph.sum(),
            "visual_ph": vis_ph.sum(), "override": ov.sum(), "wait_ph": wait_ph, "ev_unmet": ev_unmet,
            "switch": switched.sum(), "pool_missing_h": pool_missing_h, "tank_low": tank < 0.15 * p.tank_m3,
            "over_kw": over_kw, "shield": n_shield, "people_total": people.sum(), "occ_ph": people.sum() * DT_H,
            "ac_kw_units": ac_kw[:U].sum(), "ac_kw_public": ac_kw[U:].sum(), "light_kw": lamp_kw.sum(),
            "fan_kw": fan_kw.sum(), "ev_kw": ev_kw.sum(), "pump_kw": pump_kw, "elev_kw": elev_kw,
            "bess_kw": ch_kw - dis_kw, "soc": soc, "tank": tank, "price": tf.price, "t_out": tf.t_out,
            "wait_s": wait_s, "trips": trips_total, "dissat_units_ph": dissat_ph[:U].sum(),
            "dissat_public_ph": dissat_ph[U:].sum(), "empty_ac_kw": (ac_kw[:U] * ~occ).sum(),
            "fault_active": (p.fault_type > 0) & (p.fault_start <= st.t),
            # per-zone arrays for the lab UI / FDD telemetry (dead-code-eliminated in training)
            "z_t_air": ta, "z_t_sens": t_sens, "z_people": people, "z_ac_kw": ac_kw, "z_lamp_kw": lamp_kw,
            "z_fan_kw": fan_kw, "z_co2": co2, "z_co": co, "z_light": light, "z_ac_on": ac_on, "z_ac_sp": ac_sp,
            "z_vent": vent, "z_pd": pd_awake, "z_people_est": people_est, "z_lvl_cmd": lvl_avg, "ghi": tf.ghi, "z_lux": dl + p.lux_full * lvl_avg * lamp_fault, "z_vis": vis_frac,
            "fault_label": jnp.where(_sev(p, st, p.fault_type) > 0.3, p.fault_type, 0) * (p.fault_type > 0),
        }
        return self.get_obs(p, st2), st2, reward, done, info
