"""HomeSwarm-Sim L1 — functional JAX environment (docs/15, ADR-008).

API (JaxMARL-style)::

    obs, state = env.reset(key, params)
    obs, state, reward, done, info = env.step(key, state, actions, params)

``actions`` is int [Z, D] (one categorical per device slot, 0 = no-op). ``obs`` is an
:class:`Obs` with the per-agent observation, the shield action mask, the critic's global
state and the agent mask. All shapes are padded (MAX_ZONES, MAX_DEV_PER_ZONE, ...), so a
batch of heterogeneous houses can be ``vmap``-ed.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from homeswarm.core import estimators as est
from homeswarm.core import obs_builder as ob
from homeswarm.core import shield
from homeswarm.core.constants import (
    ACT,
    DC,
    LAMP_BRI_PCT,
    MAX_DEV_PER_ZONE,
    MAX_OCC,
    MAX_PEERS,
    MAX_ZONES,
    N_ACT_CLASSES,
    OBS_DIM,
    ZT,
)
from homeswarm.sim import actuators, appliances, light, network, occupants, sensors, solar, thermal
from homeswarm.sim.types import N_MAP_FIELDS, EnvParams, EnvState

SENSE_DIM = 18  # temp, rh, lux, presence, n_est(4), act_p(10)
ZONE_TRUTH_DIM = 24
WS_DIM = 18 + MAX_ZONES * ZONE_TRUTH_DIM + MAX_ZONES + OBS_DIM
COST_SCALE_IDR = 20.0
FAN_COOLING_C = 1.5
OVERRIDE_P_MAX = 0.2
_SHORT_ACTS = jnp.zeros(N_ACT_CLASSES, bool).at[jnp.array([ACT["toilet"], ACT["enter_leave"], ACT["idle_other"]])].set(True)
_BRI = jnp.array(LAMP_BRI_PCT, dtype=jnp.float32) / 100.0


class Obs(NamedTuple):
    obs: jnp.ndarray  # [Z, OBS_DIM]
    mask: jnp.ndarray  # [Z, D, A] bool
    world: jnp.ndarray  # [Z, WS_DIM]
    agent_mask: jnp.ndarray  # [Z] bool


class TimeFeat(NamedTuple):
    mod: jnp.ndarray
    dow: jnp.ndarray
    doy: jnp.ndarray
    t_out: jnp.ndarray
    ghi: jnp.ndarray
    rh_out: jnp.ndarray
    t_out_fc: jnp.ndarray
    ghi_fc: jnp.ndarray
    tariff: jnp.ndarray


def _interp(w, hf):
    h0 = jnp.clip(jnp.floor(hf).astype(jnp.int32), 0, w.shape[0] - 2)
    f = jnp.clip(hf - h0, 0.0, 1.0)
    return w[h0] * (1 - f) + w[h0 + 1] * f


def time_features(p: EnvParams, st: EnvState) -> TimeFeat:
    m = st.start_min % 1440 + st.t
    mod = m % 1440
    dow = (st.start_min // 1440 + m // 1440) % 7
    hf = m / 60.0
    now = _interp(p.weather, hf)
    fc = _interp(p.weather, hf + 1.0)
    tariff = p.tariff_mult[(mod // 60).astype(jnp.int32)]
    return TimeFeat(
        mod.astype(jnp.float32), dow, p.day_of_year0 + m // 1440, now[0] + p.t_out_offset, now[1], now[2],
        fc[0] + p.t_out_offset, fc[1], tariff,
    )


def _sched(s, t):
    return (s[0] >= 0) & (t >= s[0]) & (t < s[1])


class HomeSwarmEnv:
    """Stateless environment object; all state is in :class:`EnvState`."""

    def __init__(self, shield_cfg: shield.ShieldConfig | None = None, random_start: bool = True):
        self.shield_cfg = shield_cfg or shield.ShieldConfig.from_yaml()
        self.random_start = random_start
        self.n_agents = MAX_ZONES
        self.n_slots = MAX_DEV_PER_ZONE

    # ------------------------------------------------------------------ reset
    def reset(self, key, p: EnvParams):
        ks = jax.random.split(key, 6)
        if self.random_start:
            start = jax.random.randint(ks[0], (), 0, 7 * 1440)
        else:
            start = jnp.int32(0)
        z, d, o = MAX_ZONES, MAX_DEV_PER_ZONE, MAX_OCC
        st0 = EnvState(
            t=jnp.int32(0), start_min=start,
            t_air=jnp.zeros(z), t_mass=jnp.zeros(z), w_hum=jnp.zeros(z),
            dev_on=jnp.zeros((z, d), bool), dev_level=jnp.zeros((z, d)), dev_aux=jnp.full((z, d), 0.394),
            ac_comp=jnp.zeros((z, d)), since_switch=jnp.full((z, d), 30.0), hold_until=jnp.full((z, d), -1),
            bel_on=jnp.zeros((z, d), bool), bel_level=jnp.zeros((z, d)),
            activity=jnp.zeros(o, jnp.int32), zone=-jnp.ones(o, jnp.int32), target_zone=-jnp.ones(o, jnp.int32),
            remaining=jnp.zeros(o), moving=jnp.zeros(o, bool),
            def_remaining=jnp.zeros(2), def_running=jnp.zeros(2, bool), def_done_today=jnp.zeros(2, bool),
            presence_p=jnp.full(z, 0.3), last_temp=jnp.zeros(z), last_lux=jnp.zeros(z),
            temp_bias=0.1 * jax.random.normal(ks[1], (z,)), habit=jnp.full((z, 24), 0.3),
            comfort_debt=jnp.zeros(z), t_pref_est=jnp.full(z, est.PREF_PRIOR_C), lux_mult_est=jnp.ones(z),
            last_override=jnp.full(z, -1000), price_level=jnp.int32(2),
            peer_alive=jnp.arange(MAX_PEERS) < p.n_peers, peer_down_until=jnp.zeros(MAX_PEERS, jnp.int32),
            owner=-jnp.ones(z, jnp.int32), rep_val=jnp.zeros((MAX_PEERS, z, N_MAP_FIELDS)),
            rep_ts=-jnp.ones((MAX_PEERS, z), jnp.int32), view_obs=jnp.zeros((z, SENSE_DIM)),
            prev_zone=-jnp.ones(o, jnp.int32), p_total_w=jnp.float32(0.0), key=ks[2],
        )
        tf = time_features(p, st0)
        t0 = jnp.clip(tf.t_out + jax.random.uniform(ks[3], (z,), minval=-0.5, maxval=1.5), 24.0, 33.0)
        w0 = thermal.w_from(tf.t_out, tf.rh_out) * jnp.ones(z)
        night = (tf.mod < 360) | (tf.mod >= 22 * 60)
        act0 = jnp.where(night, ACT["sleep"], ACT["idle_other"]) * jnp.ones(o, jnp.int32)
        zone0 = jnp.where(p.occ_mask, p.act_zone[jnp.arange(o), act0], -1)
        rem0 = jax.random.uniform(ks[4], (o,), minval=1.0, maxval=120.0)
        st = st0._replace(
            t_air=t0, t_mass=t0, w_hum=w0, last_temp=t0, activity=act0, zone=zone0, target_zone=zone0,
            remaining=rem0, prev_zone=zone0,
        )
        owner = network.owners(p, st.peer_alive)
        st = st._replace(owner=owner)
        # first sensor sweep so the initial observation is meaningful
        st, _, _ = self._sense(ks[5], p, st, tf, jnp.zeros(z, bool), jnp.zeros(z, bool), 0.0)
        return self.get_obs(p, st), st

    # ------------------------------------------------------------------ helpers
    def _occ_onehot(self, p, zone):
        return ((zone[:, None] == jnp.arange(MAX_ZONES)[None, :]) & p.occ_mask[:, None]).astype(jnp.float32)

    def _lux(self, p, tf, dev_on, dev_level):
        i_vert = solar.vertical_irradiance(tf.ghi, tf.doy, tf.mod / 60.0, p.latitude, p.longitude)
        curt = self._curtain(p, dev_level)
        return light.daylight(p, i_vert, curt) + light.lamp_lux(p, dev_on, dev_level), i_vert, curt

    def _curtain(self, p, dev_level):
        is_c = p.dev_class == DC["curtain"]
        n = is_c.sum(-1)
        return jnp.where(n > 0, jnp.where(is_c, dev_level, 0.0).sum(-1) / jnp.maximum(n, 1), p.fixed_curtain)

    def _sense(self, key, p, st, tf, pir_stuck, fan_zone, door_open):
        """Raw sensors → estimators (M1/M4 baselines) → delivered to owner peers (packet loss)."""
        k1, k2, k3, k4 = jax.random.split(key, 4)
        oh = self._occ_onehot(p, st.zone)
        n_people = oh.sum(0)
        living = jnp.argmax(p.zone_type == ZT["living"])
        guests = jnp.where(_sched(p.guest_sched, st.t), p.guests, 0)
        n_people = n_people + jnp.where(jnp.arange(MAX_ZONES) == living, guests, 0)
        n_mov = (oh * st.moving[:, None]).sum(0) + jnp.where(jnp.arange(MAX_ZONES) == living, 0.5 * guests, 0)
        n_still = n_people - n_mov
        lux, _, _ = self._lux(p, tf, st.dev_on, st.dev_level)
        rh = thermal.rh_from(st.t_air, st.w_hum)
        raw = sensors.raw_signals(k1, p, n_mov, n_still, n_people, fan_zone, st.t_air, rh, lux, st.temp_bias,
                                  st.last_temp, pir_stuck, jnp.zeros(MAX_ZONES, bool) | (door_open > 0))
        pres = est.presence_update(jnp, st.presence_p, raw.pir, raw.mmwave, p.has_pir, p.has_mmwave)
        n_est = est.n_est_from(jnp, pres, raw.mmw_energy)
        act_hist = (oh[:, :, None] * jax.nn.one_hot(st.activity, N_ACT_CLASSES)[:, None, :]).sum(0)
        act_p = sensors.perception_activity(k2, act_hist, n_people > 0, p.has_pir | p.has_mmwave)
        temp = jnp.where(p.has_temp, raw.temp_c, jnp.nan)
        lux_m = jnp.where(p.has_lux, raw.lux, jnp.nan)
        rh_m = jnp.where(p.has_temp, raw.rh, jnp.nan)
        block = jnp.concatenate([temp[:, None], rh_m[:, None], lux_m[:, None], pres[:, None], n_est, act_p], -1)
        delivered = (jax.random.uniform(k3, (MAX_ZONES,)) >= p.p_loss) & (st.owner >= 0)
        view = jnp.where(delivered[:, None], block, st.view_obs)
        # unsensed fields fall back to neutral values (temp from neighbours' average comes via map)
        view = view.at[:, 0].set(jnp.where(jnp.isnan(view[:, 0]), 27.0, view[:, 0]))
        view = view.at[:, 1].set(jnp.where(jnp.isnan(view[:, 1]), 65.0, view[:, 1]))
        view = view.at[:, 2].set(jnp.where(jnp.isnan(view[:, 2]), 100.0, view[:, 2]))
        hour = (tf.mod // 60).astype(jnp.int32) * jnp.ones(MAX_ZONES, jnp.int32)
        habit = est.habit_update(jnp, st.habit, hour, pres)
        del k4
        st = st._replace(presence_p=pres, last_temp=raw.temp_c, last_lux=lux, view_obs=view, habit=habit)
        return st, raw, block

    def action_mask(self, p, st, tf):
        sleep_mode = st.view_obs[:, 8 + ACT["sleep"]] > 0.5
        hold = st.t < st.hold_until
        return shield.action_mask(
            jnp, self.shield_cfg, p.dev_class, jnp.ones_like(hold), hold, st.since_switch, st.bel_on,
            st.view_obs[:, 3], tf.mod, sleep_mode, st.p_total_w > p.p_cap_w,
        )

    # ------------------------------------------------------------------ observation
    def get_obs(self, p: EnvParams, st: EnvState) -> Obs:
        tf = time_features(p, st)
        price = appliances.SHADOW_MULT[st.price_level]
        glob = ob.global_features(jnp, tf.mod, tf.dow, tf.tariff, price, tf.t_out, tf.ghi, tf.t_out_fc, tf.ghi_fc,
                                  tf.rh_out, p.reward_w)
        v = st.view_obs
        act_p = v[:, 8:18]
        occ_fc = est.habit_forecast(jnp, st.habit, tf.mod * jnp.ones(MAX_ZONES))
        lux_tgt = light.target_lux(jnp.argmax(act_p, -1), st.lux_mult_est)
        min_ov = jnp.minimum((st.t - st.last_override).astype(jnp.float32), 1000.0)
        vals, age = network.neighbor_view(p, st.t, st.owner, st.rep_val, st.rep_ts, p.map_half_life_s)
        nb_valid = (p.neighbors >= 0) & (st.owner >= 0)[:, None] & (p.map_mode > 0)
        house_pres = jnp.maximum(v[:, 3].max(), jnp.where(nb_valid, vals[..., 0], 0.0).max())
        mode = est.infer_mode(jnp, act_p[:, ACT["sleep"]], house_pres * jnp.ones(MAX_ZONES),
                              p.reward_w[2] > 1.5)
        zone = ob.zone_features(jnp, v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4:8], act_p, occ_fc, st.comfort_debt,
                                st.t_pref_est, lux_tgt, min_ov, mode)
        vals = ob.neighbor_decay(jnp, vals, age, p.map_half_life_s, v[:, 0], p.map_mode == 2)
        neigh = ob.neighbor_features(jnp, vals[..., 0], vals[..., 3], vals[..., 1], vals[..., 2], vals[..., 4:6],
                                     jnp.minimum(age, 6000.0), nb_valid)
        power = self._slot_power(p, st)
        dev = ob.device_features(jnp, p.dev_class, st.bel_on, st.bel_level, st.dev_aux,
                                 jnp.ones_like(st.bel_on), st.since_switch, power)
        obs = ob.assemble(jnp, glob, zone, neigh, dev) * p.zone_mask[:, None]
        mask = self.action_mask(p, st, tf)
        world = self._world_state(p, st, tf, glob, obs)
        return Obs(obs, mask, world, p.zone_mask & (st.owner >= 0))

    def _slot_power(self, p, st):
        """Power visible to agents: metered AC (plug/CT), and monitoring plugs."""
        is_ac = p.dev_class == DC["ac"]
        cop = thermal.ac_cop(p.ac_cop, 30.0, st.t_air[:, None])
        p_ac = jnp.where(is_ac & st.dev_on, thermal.ac_capacity(p.ac_cap_w, 30.0) * st.ac_comp / cop + thermal.AC_FAN_W, 0.0)
        is_fan = p.dev_class == DC["fan"]
        p_fan = jnp.where(is_fan & st.dev_on, p.fan_w, 0.0)
        return jnp.where(is_ac & p.ac_metered, p_ac, 0.0) + p_fan

    def _world_state(self, p, st, tf, glob, obs):
        oh = self._occ_onehot(p, st.zone)
        n = oh.sum(0)
        act_hist = (oh[:, :, None] * jax.nn.one_hot(st.activity, N_ACT_CLASSES)[:, None, :]).sum(0) / jnp.maximum(n, 1)[:, None]
        tpref = (oh * p.t_pref[:, None]).sum(0) / jnp.maximum(n, 1)
        band = (oh * p.band[:, None]).sum(0) / jnp.maximum(n, 1)
        lux, _, _ = self._lux(p, tf, st.dev_on, st.dev_level)
        is_ac = p.dev_class == DC["ac"]
        is_l = p.dev_class == DC["lamp"]
        truth = jnp.concatenate([
            ((st.t_air - 26) / 4)[:, None], ((st.t_mass - 26) / 4)[:, None],
            ((thermal.rh_from(st.t_air, st.w_hum) - 60) / 20)[:, None], (jnp.log1p(lux) / 7)[:, None],
            n[:, None], act_hist, ((tpref - 26) / 4)[:, None], band[:, None],
            (jnp.log1p(light.target_lux(jnp.argmax(act_hist, -1), 1.0)) / 7)[:, None],
            jnp.minimum(st.comfort_debt / 30, 3)[:, None], (st.ac_comp * is_ac).sum(-1, keepdims=True),
            (st.dev_on & is_ac).any(-1, keepdims=True).astype(jnp.float32), self._curtain(p, st.dev_level)[:, None],
            (jnp.where(is_l & st.dev_on, st.dev_level, 0).sum(-1) / jnp.maximum(is_l.sum(-1), 1))[:, None],
            p.zone_mask[:, None].astype(jnp.float32),
        ], -1) * p.zone_mask[:, None]
        ws = jnp.concatenate([glob, truth.reshape(-1)])
        agent_id = jnp.eye(MAX_ZONES)
        return jnp.concatenate([jnp.broadcast_to(ws, (MAX_ZONES, ws.shape[0])), agent_id, obs], -1)

    # ------------------------------------------------------------------ step
    def step(self, key, st: EnvState, actions, p: EnvParams):
        ks = jax.random.split(key, 12)
        tf = time_features(p, st)
        Z = MAX_ZONES
        zr = jnp.arange(Z)
        # 1. network & placement
        alive, down = network.peers_alive(ks[0], p, st.t, st.peer_alive, st.peer_down_until)
        owner = network.owners(p, alive)
        active = (owner >= 0) & p.zone_mask
        failover = (owner != st.owner) & (st.owner >= 0) & (owner >= 0)
        # 2. shield (same mask the policy saw)
        mask = self.action_mask(p, st, tf)
        acts = jnp.where(active[:, None], actions.astype(jnp.int32), 0)
        safe, intervened = shield.project(jnp, acts, mask)
        n_shield = (intervened & (acts > 0)).sum()
        # 3. actuators
        on, lvl, aux, bon, blvl, since, n_sw = actuators.apply(
            ks[1], p, safe, st.dev_on, st.dev_level, st.dev_aux, st.bel_on, st.bel_level, st.since_switch)
        on, bon = actuators.ac_desync(ks[2], p, on, bon)
        # 4. energy agent + deferrable loads
        price_level, start = appliances.ea_rule(p, tf.mod, tf.tariff, st.p_total_w, st.def_remaining,
                                                st.def_running, st.def_done_today)
        def_running = st.def_running | start
        def_rem = jnp.where(start, p.deferrable_dur, st.def_remaining) - def_running
        finished = def_running & (def_rem <= 0)
        def_running = def_running & ~finished
        def_done = jnp.where(tf.mod == 0, False, st.def_done_today | finished)
        # 5. physics
        oh = self._occ_onehot(p, st.zone)
        kitchen = jnp.where((p.zone_type == ZT["kitchen"]).any(), jnp.argmax(p.zone_type == ZT["kitchen"]), -1)
        living = jnp.argmax(p.zone_type == ZT["living"])
        q_int, q_lat, p_appl, appl_on = appliances.activity_power(p, oh, st.activity, kitchen, living)
        guests = jnp.where(_sched(p.guest_sched, st.t), p.guests, 0)
        q_int = q_int + jnp.where(zr == living, 80.0 * guests, 0.0)
        lamp_w = light.lamp_power(p, on, lvl)
        is_fan = p.dev_class == DC["fan"]
        fan_w = jnp.where(is_fan & on, p.fan_w, 0.0)
        q_int = q_int + 0.9 * lamp_w.sum(-1) + fan_w.sum(-1)
        lux_now, i_vert, curt = self._lux(p, tf, on, lvl)
        q_sol = (p.win_area * p.shgc[:, None] * i_vert[p.win_orient]).sum(-1) * (1.0 - p.tau_curtain * curt)
        q_sol = q_sol * p.zone_mask
        is_ac = p.dev_class == DC["ac"]
        w_out = thermal.w_from(tf.t_out, tf.rh_out)
        t_air, t_mass, w_hum, comp, p_ac_slot, ledger = thermal.step(
            p, st.t_air, st.t_mass, st.w_hum, st.ac_comp, on & is_ac, 22.0 + 6.0 * lvl, 0.5 * q_sol, 0.5 * q_sol,
            q_int * p.zone_mask, q_lat * p.zone_mask, tf.t_out, w_out)
        lux = lux_now
        # 6. occupants advance
        act, zone, tgt, rem, moving, _ = occupants.occupant_step(
            ks[3], p, st.activity, st.zone, st.target_zone, st.remaining, tf.mod)
        oh_new = self._occ_onehot(p, zone)
        arrived = (zone >= 0) & (zone != st.zone) & p.occ_mask
        arrivals_z = (oh_new * arrived[:, None]).sum(0)
        # 7. discomfort (per occupant → zone)
        fan_zone = (is_fan & on).any(-1)
        zo = jnp.maximum(zone, 0)
        present = (zone >= 0) & p.occ_mask
        t_eff = t_air[zo] - FAN_COOLING_C * fan_zone[zo]
        th_ex = jnp.maximum(jnp.abs(t_eff - p.t_pref) - p.band, 0.0) * present
        vd_o = light.visual_discomfort(lux[zo], act, p.lux_mult) * present
        n_z = oh_new.sum(0)
        td_z = (oh_new * th_ex[:, None]).sum(0) / jnp.maximum(n_z, 1)
        vd_z = (oh_new * vd_o[:, None]).sum(0) / jnp.maximum(n_z, 1)
        # 8. user model — overrides
        (on, lvl, aux, bon, blvl, since, hold_until, n_ov, t_pref_est, lux_mult_est, last_ov, ov_kind) = self._user_model(
            ks[4], p, st, act, zone, oh_new, present, t_eff, th_ex, vd_o, lux, on, lvl, aux, bon, blvl, since)
        # 9. totals, prices
        p_ac_z = p_ac_slot.sum(-1)
        p_def = (def_running * p.deferrable_w).sum()
        p_total = p_ac_z.sum() + lamp_w.sum() + fan_w.sum() + p_appl + p_def
        energy_z = (p_ac_z + lamp_w.sum(-1) + fan_w.sum(-1)) / 60000.0
        shadow = appliances.SHADOW_MULT[price_level]
        cost_z = energy_z * p.price_base * shadow
        # 10. reward (docs/15 §7)
        w = p.reward_w
        antic = arrivals_z * (td_z < 1e-6) * (vd_z < 1e-6)
        r_local = -(w[0] * td_z + w[1] * vd_z + w[2] * cost_z / COST_SCALE_IDR + w[3] * n_sw + w[4] * n_ov) + w[5] * antic
        r_local = r_local * p.zone_mask
        n_agents = jnp.maximum(p.zone_mask.sum(), 1)
        r_team = -p.w_peak * jnp.maximum(p_total - p.p_cap_w, 0.0) / p.p_cap_w
        reward = (p.alpha * r_local + (1 - p.alpha) * r_local.sum() / n_agents + r_team) * p.zone_mask
        # 11. new state + sensing
        pir_stuck = (zr == p.pir_stuck_zone) & _sched(p.pir_stuck_sched, st.t)
        door = jnp.where(_sched(p.door_open_sched, st.t), (zr == living).astype(jnp.float32), 0.0)
        st2 = st._replace(
            t=st.t + 1, t_air=t_air, t_mass=t_mass, w_hum=w_hum, dev_on=on, dev_level=lvl, dev_aux=aux, ac_comp=comp,
            since_switch=since, hold_until=hold_until, bel_on=bon, bel_level=blvl, activity=act, zone=zone,
            target_zone=tgt, remaining=rem, moving=moving, def_remaining=jnp.maximum(def_rem, 0.0),
            def_running=def_running, def_done_today=def_done,
            temp_bias=sensors.drift(ks[5], st.temp_bias, p.zone_mask),
            comfort_debt=est.comfort_debt_update(
                jnp, st.comfort_debt,
                est.comfort_estimate(jnp, st.view_obs[:, 3], st.view_obs[:, 0], t_pref_est, fan_zone)),
            t_pref_est=t_pref_est,
            lux_mult_est=lux_mult_est, last_override=last_ov, price_level=price_level, peer_alive=alive,
            peer_down_until=down, owner=owner, prev_zone=st.zone, p_total_w=p_total,
        )
        tf2 = time_features(p, st2)
        st2, raw, block = self._sense(ks[6], p, st2, tf2, pir_stuck, fan_zone, door)
        # 12. publish to Home Field Map and gossip
        v = st2.view_obs
        is_l = p.dev_class == DC["lamp"]
        published = jnp.stack([
            v[:, 3], v[:, 0], st2.comfort_debt, v[:, 3] * (v[:, 8:18] * _SHORT_ACTS).sum(-1),
            (bon & is_ac).any(-1).astype(jnp.float32),
            jnp.where(is_l & bon, blvl, 0).sum(-1) / jnp.maximum(is_l.sum(-1), 1),
        ], -1)
        published = jnp.where((p.map_mode > 0), published, 0.0)
        rep_val, rep_ts, n_bytes = network.gossip(ks[7], p, st2.t, alive, owner, st.rep_val, st.rep_ts, published)
        st2 = st2._replace(rep_val=rep_val, rep_ts=rep_ts, key=ks[8])
        done = st2.t >= p.episode_steps
        occupied = n_z > 0
        info = {
            "energy_kwh": p_total / 60000.0,
            "cost": p_total / 60000.0 * p.price_base * tf.tariff,
            "p_total_w": p_total,
            "tdh": td_z.sum() / 60.0,
            "vdh": vd_z.sum() / 60.0,
            "overrides": n_ov.sum(),
            "switches": n_sw.sum(),
            "shield": n_shield,
            "arrivals": arrivals_z.sum(),
            "antic": antic.sum(),
            "occ_zone_min": occupied.sum(),
            "active_frac": active.sum() / n_agents,
            "failover": failover.sum(),
            "bytes": n_bytes,
            "presence_mae": (jnp.abs(st2.presence_p - (n_z > 0)) * p.zone_mask * (p.has_pir | p.has_mmwave)).sum(),
            "door_open": door.sum() > 0,
            "anyone_home": present.any(),
            "cost_c": td_z,
            "reset_hidden": failover,
            "pir": raw.pir,
            "ov_kind": ov_kind,  # [thermal, visual, nuisance] overrides this step
            # raw physical signals + true per-zone state (HIL world / dashboards; DCE'd in training)
            "raw_mmwave": raw.mmwave, "raw_energy": raw.mmw_energy, "raw_temp": raw.temp_c, "raw_rh": raw.rh,
            "raw_lux": raw.lux, "raw_door": raw.door, "sense_block": block, "lux": lux, "td_z": td_z, "vd_z": vd_z,
            "p_ac_z": p_ac_z, "lamp_w": lamp_w, "fan_w": fan_w, "p_appl": p_appl, "appl_on": appl_on,
            "def_running": def_running, "ghi": tf.ghi, "rh_out": tf.rh_out, "t_out_fc": tf.t_out_fc,
            "ghi_fc": tf.ghi_fc, "tariff": tf.tariff, "minute": tf.mod, "dow": tf.dow,
            "t_out": tf.t_out,
            "mean_t_occ": (t_air * occupied).sum() / jnp.maximum(occupied.sum(), 1),
        }
        _ = ledger
        return self.get_obs(p, st2), st2, reward, done, info

    def _user_model(self, key, p, st, act, zone, oh, present, t_eff, th_ex, vd_o, lux, on, lvl, aux, bon, blvl, since):
        ks = jax.random.split(key, 6)
        O = act.shape[0]
        awake = act != ACT["sleep"]
        p_th = jax.nn.sigmoid(p.beta_ov * (th_ex - 1.0)) * OVERRIDE_P_MAX * (th_ex > 0) * awake
        # v1.1.0: a sleeping occupant does not fight an awake room-mate over the light (the v1.0.0
        # model produced an uncontrollable on/off override ping-pong between them)
        awake_in_zone = (oh * (awake & present)[:, None]).sum(0) > 0
        sleeper_may = awake | ~awake_in_zone[jnp.maximum(zone, 0)]
        p_vis = jax.nn.sigmoid(p.beta_ov * (vd_o - 1.0)) * OVERRIDE_P_MAX * (vd_o > 0) * sleeper_may
        ov_th = (jax.random.uniform(ks[0], (O,)) < p_th) & present
        ov_vis = (jax.random.uniform(ks[1], (O,)) < p_vis) & present
        ov_noise = (jax.random.uniform(ks[2], (O,)) < p.p_noise_ov) & present & awake
        hot = t_eff > p.t_pref
        sp_wish = jnp.clip(jnp.round(p.t_pref + 0.5 * jax.random.normal(ks[3], (O,))), 22, 28)
        # zone-level: first overriding occupant decides
        def pick(flag):
            m = oh * flag[:, None]  # [O, Z]
            return m.any(0), jnp.argmax(m, 0)
        th_z, th_o = pick(ov_th)
        vis_z, vis_o = pick(ov_vis)
        nz_z, _ = pick(ov_noise)
        is_ac = p.dev_class == DC["ac"]
        is_fan = p.dev_class == DC["fan"]
        is_l = p.dev_class == DC["lamp"]
        has_ac = is_ac.any(-1)
        hot_z = hot[th_o]
        sp_z = (sp_wish[th_o] - 22.0) / 6.0
        # thermal: AC (or fan) toward wish
        ac_set = th_z[:, None] & is_ac
        new_on = jnp.where(ac_set, hot_z[:, None], on)
        new_lvl = jnp.where(ac_set & hot_z[:, None], sp_z[:, None], lvl)
        fan_set = th_z[:, None] & is_fan & ~has_ac[:, None]
        new_on = jnp.where(fan_set, hot_z[:, None], new_on)
        # visual: set lamp level to hit the occupant's target
        tgt = light.target_lux(act[vis_o], p.lux_mult[vis_o])
        full = jnp.where(is_l, p.lamp_lm, 0.0).sum(-1) * p.lamp_uf / p.area_m2
        day = jnp.maximum(lux - light.lamp_lux(p, on, lvl), 0.0)
        frac = jnp.clip((tgt - day) / jnp.maximum(full, 1.0), 0.0, 1.0)
        idx = jnp.clip(jnp.searchsorted(_BRI, frac), 0, len(LAMP_BRI_PCT) - 1)
        lv = _BRI[idx]
        sleeping = act[vis_o] == ACT["sleep"]
        lv = jnp.where(sleeping, 0.0, lv)
        lamp_set = vis_z[:, None] & is_l
        new_on = jnp.where(lamp_set, (lv > 0)[:, None], new_on)
        new_lvl = jnp.where(lamp_set, lv[:, None], new_lvl)
        # nuisance override: random lamp level
        rnd = _BRI[jax.random.randint(ks[4], (MAX_ZONES,), 0, len(LAMP_BRI_PCT))]
        noise_set = nz_z[:, None] & is_l & ~lamp_set
        new_on = jnp.where(noise_set, (rnd > 0)[:, None], new_on)
        new_lvl = jnp.where(noise_set, rnd[:, None], new_lvl)
        changed = (new_on != on) | (jnp.abs(new_lvl - lvl) > 1e-3)
        detectable = ~is_ac | p.ac_metered
        hold_until = jnp.where(changed & detectable, st.t + int(self.shield_cfg.override_hold_min), st.hold_until)
        bon = jnp.where(changed & detectable, new_on, bon)
        blvl = jnp.where(changed & detectable, new_lvl, blvl)
        since = jnp.where(changed, 0.0, since)
        n_ov = (changed.any(-1)).astype(jnp.float32)
        # M8 baseline estimate updates (from detectable overrides only)
        th_det = th_z & (changed & detectable & (is_ac | is_fan)).any(-1)
        obs_pref = jnp.where(has_ac, sp_wish[th_o], jnp.where(hot_z, t_eff[th_o] - 1.0, t_eff[th_o] + 1.0))
        t_pref_est = est.pref_update(jnp, st.t_pref_est, obs_pref, th_det)
        vis_det = vis_z & (changed & is_l).any(-1)
        dark = tgt > lux
        lux_mult_est = jnp.clip(jnp.where(vis_det, st.lux_mult_est * jnp.where(dark, 1.1, 0.9), st.lux_mult_est), 0.5, 2.0)
        last_ov = jnp.where(changed.any(-1), st.t, st.last_override)
        ov_kind = jnp.stack([(th_z & (changed & (is_ac | is_fan)).any(-1)).sum(),
                                   (vis_z & (changed & lamp_set).any(-1)).sum(),
                                   (nz_z & (changed & noise_set).any(-1)).sum()])
        return new_on, new_lvl, aux, bon, blvl, since, hold_until, n_ov, t_pref_est, lux_mult_est, last_ov, ov_kind
