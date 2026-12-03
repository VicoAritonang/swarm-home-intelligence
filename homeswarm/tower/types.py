"""Pytrees of TowerSwarm-Sim (docs/21 §3). Shapes: Z zones (units first, then public), U unit slots,
R = RES_PER_UNIT resident slots per unit, E thermal edges, V EV chargers, K neighbour slots, H weather hours.
"""

from __future__ import annotations

from typing import Any, NamedTuple

Array = Any


class TowerParams(NamedTuple):
    # --- layout ---------------------------------------------------------------------------------
    zmask: Array  # bool [Z] physical zone exists
    amask: Array  # bool [Z] agent slot exists (zones with controllable equipment + building agent)
    ztype: Array  # int [Z]
    floor: Array  # int [Z] (-2..F+1)
    area: Array  # m² [Z]
    vol: Array  # m³ [Z]
    nb_idx: Array  # int [Z, K] neighbours for mean-field obs (-1 none)
    floor_ll: Array  # int [Z] lift-lobby zone of the zone's floor (-1 none)
    floor_corr: Array  # int [Z] corridor zone of the zone's floor (-1 none)
    peer: Array  # int [Z] edge peer that hosts the zone's agent
    edge_i: Array  # int [E] thermal coupling edges (padded with 0, ua=0)
    edge_j: Array  # int [E]
    edge_ua: Array  # W/K [E]
    # --- thermal 2R2C -------------------------------------------------------------------------------
    c_air: Array
    c_mass: Array
    ua_am: Array
    ua_ao: Array  # envelope + infiltration W/K
    infil_ach: Array
    win_area: Array  # [Z, 2]
    win_orient: Array  # int [Z, 2]
    shgc: Array
    k_dl: Array  # daylight lux per (W/m² · m²/m²)
    ground_coupled: Array  # bool [Z] basements: outdoor temp replaced by ground temp
    # --- equipment ------------------------------------------------------------------------------------
    has_ac: Array  # bool [Z]
    ac_cap_w: Array
    ac_cop: Array
    ac_inverter: Array  # bool [Z]
    lamp_w: Array  # installed lighting W at 100 % [Z]
    lux_full: Array  # lux at 100 % [Z]
    lux_target: Array
    vent_ach: Array  # [Z, 3] outdoor-air ACH per vent level
    vent_qmax: Array  # m³/s at the highest level [Z]
    sfp_kw: Array  # kW per m³/s at max [Z]
    has_counter: Array  # bool [Z] ToF people counter (else mmWave presence only)
    pir_only: Array  # bool [Z] presence lighting uses PIR (misses still people) instead of mmWave
    met: Array
    dwell: Array
    still: Array
    egress: Array  # bool [Z]
    # --- residents / units ----------------------------------------------------------------------------
    rmask: Array  # bool [U, R]
    persona: Array  # int [U, R]
    religious: Array  # [U, R] propensity to visit musholla at prayer times
    has_car: Array  # bool [U, R] drives (transit via basement instead of lobby)
    t_pref: Array  # resident AC set-point °C [U]
    ac_tol: Array  # °C above t_pref before an awake resident switches the AC on [U]
    leave_on: Array  # probability AC is left on when the unit empties [U]
    night_ac: Array  # probability AC runs while asleep [U]
    opt_in: Array  # bool [U] enrolled in the demand-flex programme (agent may act)
    has_unit_sensor: Array  # bool [U] presence sensor + smart IR/AC controller in the unit
    r_out: Array  # [P, 24, 2, S] hourly rates home → state (weekday/weekend)
    r_back: Array  # [P, 24, 2, S] hourly rates state → home
    # --- calendar / visitors --------------------------------------------------------------------------
    event_start: Array  # int [MAX_EVENTS] step (-1 none) — function-hall bookings (known in advance)
    event_end: Array
    event_n: Array  # attendees
    courier_rate: Array  # couriers per hour per 100 units [24]
    # --- weather / time ---------------------------------------------------------------------------------
    weather: Array  # [H, 3] T_out, GHI, RH
    latitude: Array
    longitude: Array
    day_of_year0: Array
    start_dow: Array  # int day-of-week of step 0
    t_ground: Array
    # --- energy plant ------------------------------------------------------------------------------------
    k_wbp: Array
    contract_kw: Array
    base_kw: Array  # common base load (security, CCTV, controllers)
    pv_kwp: Array
    bess_kwh: Array
    bess_kw: Array
    ev_mask: Array  # bool [V]
    ev_kw: Array
    ev_arr_mu: Array  # minute-of-day mean arrival [V]
    ev_dep_mu: Array
    ev_need_mu: Array  # kWh
    pump_kw: Array
    pump_m3_step: Array
    tank_m3: Array
    water_lpm: Array  # litres/min per awake resident at home (scaled by daily profile)
    pool_kw: Array
    pool_steps_req: Array
    n_cars: Array
    elev_standby_kw: Array
    elev_trip_kwh: Array
    # --- operations / faults / network ----------------------------------------------------------------------
    fault_type: Array  # int [Z] injected fault (0 none)
    fault_start: Array  # int [Z] step
    fault_ramp: Array  # steps to full severity [Z]
    fault_sign: Array  # [Z] ±1 (sensor drift direction)
    p_loss: Array  # map gossip loss
    crash_peer: Array  # int (-1 none)
    crash_sched: Array  # [2] steps
    episode_steps: Array
    alpha: Array  # individual vs team reward mix


class TowerState(NamedTuple):
    t: Array
    t_air: Array  # [Z]
    t_mass: Array
    w_hum: Array
    co2: Array  # ppm [Z]
    co: Array  # ppm [Z] (basement)
    ac_on: Array  # bool [Z] (units: resident AC actual state)
    ac_sp: Array  # [Z]
    ac_comp: Array  # [Z]
    light: Array  # int mode [Z]
    vent: Array  # int level [Z]
    since_switch: Array  # minutes [Z]
    n_switch_day: Array  # [Z]
    # residents
    rstate: Array  # int [U, R]
    unit_sp_res: Array  # resident's own set-point [U]
    unit_res_on: Array  # bool [U] resident's intended AC state
    dr_mode: Array  # int [U] agent DR action in force
    hold_until: Array  # int [U] override hold (agent action ignored)
    empty_min: Array  # [U] minutes since the unit became empty
    # people & sensing
    people: Array  # true occupancy [Z]
    people_est: Array  # sensed occupancy [Z]
    presence: Array  # sensed presence prob [Z]
    t_sens: Array  # sensed temperature [Z]
    habit: Array  # [Z, 24] EMA occupancy per hour (CrowdCast baseline)
    lift_arr: Array  # [Z] lift arrivals on the zone's floor last step
    # plant
    soc: Array  # kWh
    tank: Array  # m³
    pool_done: Array  # steps today
    ev_conn: Array  # bool [V]
    ev_need: Array  # kWh [V]
    ev_dep: Array  # int step of departure [V]
    ev_arr: Array  # int step of next arrival [V]
    cars: Array  # elevators in service
    flex: Array  # int flex signal level broadcast to all agents
    pump_on: Array  # int transfer pumps running
    p_grid_kw: Array
    peak_today: Array
    # map (stigmergy) + network
    map_val: Array  # [Z, F] published field values
    map_age: Array  # [Z] steps since last successful publish
    fault_fixed: Array  # bool [Z] maintenance has repaired the fault
    key: Array


MAP_FIELDS = 4  # temp, people, p_dissat, ac_on
