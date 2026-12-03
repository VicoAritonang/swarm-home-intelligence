"""Pytrees for HomeSwarm-Sim (docs/15 §1). NamedTuples are JAX pytrees out of the box.

Shapes: Z = zones (padded), D = device slots per zone, O = occupants, P = peers,
H = weather hours, A = activities, B = hour buckets.
"""

from __future__ import annotations

from typing import Any, NamedTuple

Array = Any


class EnvParams(NamedTuple):
    # --- layout -----------------------------------------------------------
    zone_mask: Array  # bool [Z]
    zone_type: Array  # int [Z]
    area_m2: Array  # [Z]
    volume_m3: Array  # [Z]
    neighbors: Array  # int [Z, N] (-1 = none)
    adj_ua: Array  # [Z, Z] effective inter-zone conductance W/K (incl. door factor)
    corridor_idx: Array  # int scalar (-1 = no corridor)
    # --- thermal 2R2C ------------------------------------------------------
    c_air: Array  # J/K [Z]
    c_mass: Array  # J/K [Z]
    ua_am: Array  # W/K air↔mass [Z]
    ua_ao: Array  # W/K air↔outdoor (walls, windows, infiltration) [Z]
    ach: Array  # air changes per hour [Z]
    win_area: Array  # m² [Z, 2]
    win_orient: Array  # int [Z, 2] 0=N 1=E 2=S 3=W
    shgc: Array  # [Z]
    tau_curtain: Array  # thermal effectiveness of closed curtain [Z]
    k_daylight: Array  # lux per (W/m² · m²/m²) [Z]
    fixed_curtain: Array  # closed fraction when no motorised curtain [Z]
    # --- devices -------------------------------------------------------------
    dev_class: Array  # int [Z, D]
    lamp_lm: Array  # [Z, D]
    lamp_uf: Array  # utilisation × task factor [Z]
    ac_cap_w: Array  # nominal cooling W [Z, D]
    ac_cop: Array  # nominal COP [Z, D]
    ac_inverter: Array  # bool [Z, D]
    ac_metered: Array  # bool [Z, D] (plug/CT monitor → state observable)
    fan_w: Array  # [Z, D]
    plug_kind: Array  # int [Z, D] appliance index monitored by a plug (-1)
    # --- sensors ------------------------------------------------------------
    has_pir: Array  # bool [Z]
    has_mmwave: Array  # bool [Z]
    has_temp: Array  # bool [Z]
    has_lux: Array  # bool [Z]
    # --- occupants ------------------------------------------------------------
    occ_mask: Array  # bool [O]
    persona: Array  # int [O]
    act_zone: Array  # int [O, A] zone index for each activity (-1 = away)
    t_pref: Array  # [O]
    band: Array  # [O]
    lux_mult: Array  # [O]
    beta_ov: Array  # [O]
    p_noise_ov: Array  # per-minute nuisance override prob [O]
    trans: Array  # [5 personas, B, A, A] transition probabilities
    dur_mu: Array  # [5, B, A] log-normal mu (minutes)
    dur_sigma: Array  # [5, B, A]
    # --- weather / time -------------------------------------------------------
    weather: Array  # [H, 3] (T_out °C, GHI W/m², RH %)
    latitude: Array  # deg
    longitude: Array
    day_of_year0: Array  # int
    # --- energy -----------------------------------------------------------------
    tariff_mult: Array  # [24] multiplier per hour
    price_base: Array  # currency per kWh
    p_cap_w: Array  # contracted power
    deferrable_w: Array  # [2] (water heater, washing machine)
    deferrable_dur: Array  # [2] minutes
    deferrable_release: Array  # [2] minute-of-day released
    deferrable_deadline: Array  # [2] minute-of-day deadline
    # --- network / placement ------------------------------------------------------
    rank: Array  # int [Z, P] HRW failover order per zone agent
    n_peers: Array  # int
    arch: Array  # int 0 = decentral+failover, 1 = decentral no failover, 2 = centralized
    map_mode: Array  # int 0 = no map, 1 = map no decay, 2 = map + decay
    map_half_life_s: Array  # scalar
    p_loss: Array  # packet loss
    crash_rate_day: Array  # Poisson rate per peer per day
    crash_sched: Array  # [P, 2] scheduled (start, end) step; -1 none
    partition_sched: Array  # [2] (start, end) step
    peer_group: Array  # int [P] partition groups
    # --- sensor faults (scheduled) ----------------------------------------------------
    sensor_dropout_p: Array
    pir_stuck_zone: Array  # int (-1 none)
    pir_stuck_sched: Array  # [2]
    door_open_sched: Array  # [2] steps (SC-10 anomaly)
    # --- scenario knobs -------------------------------------------------------------------
    t_out_offset: Array  # heat wave etc.
    guests: Array  # int extra people in living zone
    guest_sched: Array  # [2]
    episode_steps: Array  # int
    reward_w: Array  # [6] objective weights w
    alpha: Array  # individual vs team
    w_peak: Array
    fault_training: Array  # bool: random faults active


class EnvState(NamedTuple):
    t: Array  # int step within episode
    start_min: Array  # absolute minute offset of t=0 (minute-of-week aligned)
    # thermal
    t_air: Array  # [Z]
    t_mass: Array  # [Z]
    w_hum: Array  # humidity ratio kg/kg [Z]
    # devices (actual)
    dev_on: Array  # bool [Z, D]
    dev_level: Array  # [Z, D]
    dev_aux: Array  # [Z, D]
    ac_comp: Array  # compressor duty [Z, D]
    since_switch: Array  # minutes [Z, D]
    hold_until: Array  # step [Z, D]
    # agent's belief of devices (IR open loop)
    bel_on: Array
    bel_level: Array
    # occupants
    activity: Array  # int [O]
    zone: Array  # int [O] (-1 away)
    target_zone: Array  # int [O]
    remaining: Array  # minutes [O]
    moving: Array  # bool [O] (just changed / active activity)
    # deferrable loads
    def_remaining: Array  # [2] minutes left to run
    def_running: Array  # bool [2]
    def_done_today: Array  # bool [2]
    # sensing / estimation
    presence_p: Array  # [Z]
    last_temp: Array  # [Z]
    last_lux: Array  # [Z]
    temp_bias: Array  # [Z]
    habit: Array  # [Z, 24]
    comfort_debt: Array  # [Z]
    t_pref_est: Array  # [Z]
    lux_mult_est: Array  # [Z]
    last_override: Array  # step [Z]
    price_level: Array  # int
    # network
    peer_alive: Array  # bool [P]
    peer_down_until: Array  # step [P]
    owner: Array  # int [Z] current owner peer (-1 none)
    rep_val: Array  # [P, Z, F] peer replicas of published map fields
    rep_ts: Array  # [P, Z] step of the replica cell
    view_obs: Array  # [Z, ZONE_DIM] last received own-zone sensor features
    # bookkeeping
    prev_zone: Array  # [O]
    p_total_w: Array
    key: Array  # PRNG key for internal randomness


# Map fields published per zone: presence_p, temp, comfort_debt, next_zone_p, intent_cool, intent_light
N_MAP_FIELDS = 6
