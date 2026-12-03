"""Taxonomies, padding sizes, action tables and economic constants of TowerSwarm-Sim (docs/21).

Everything that the simulator, the baselines, the learners and the lab UI must agree on lives here.
"""

from __future__ import annotations

from typing import Final

# --- padding ------------------------------------------------------------------------------------
MAX_UNITS: Final = 200  # zone slots 0..199 are residential units (padded)
MAX_PUBLIC: Final = 56  # zone slots 200..255 are public zones
MAX_Z: Final = MAX_UNITS + MAX_PUBLIC
RES_PER_UNIT: Final = 4  # resident slots per unit (padded)
K_NB: Final = 6  # neighbour slots per zone
MAX_EV: Final = 16
MAX_EVENTS: Final = 8
MAX_PEERS: Final = 8
DT_S: Final = 300.0  # agent step = 5 minutes
STEPS_PER_DAY: Final = 288

# --- zones ----------------------------------------------------------------------------------------
ZONE_TYPES: Final = (
    "unit", "corridor", "lift_lobby", "lobby", "gym", "hall", "cowork", "kids", "musholla", "office", "basement",
)
TZ = {n: i for i, n in enumerate(ZONE_TYPES)}
N_ZT: Final = len(ZONE_TYPES)
AGENT_TYPES: Final = (*ZONE_TYPES, "building")  # building = energy/plant agent (one per tower)
N_AGENT_TYPES: Final = len(AGENT_TYPES)
BUILDING_SLOT: Final = MAX_Z - 1  # the last public slot hosts the building agent (no physical zone)

# Lighting: installed power density W/m² (≤ SNI 6197:2020 limits) and maintained-lux targets.
LPD_W_M2: Final = {"unit": 0.0, "corridor": 5.0, "lift_lobby": 6.0, "lobby": 8.0, "gym": 8.0, "hall": 10.0,
                   "cowork": 8.0, "kids": 8.0, "musholla": 6.0, "office": 7.0, "basement": 2.5}
LUX_TARGET: Final = {"unit": 0.0, "corridor": 100.0, "lift_lobby": 150.0, "lobby": 200.0, "gym": 300.0,
                     "hall": 300.0, "cowork": 350.0, "kids": 300.0, "musholla": 200.0, "office": 350.0,
                     "basement": 50.0}
LUX_PER_W_M2: Final = 55.0  # LED 110 lm/W × UF·MF 0.5
# metabolic rate (met) of people in the zone — input to ComfortNet
MET: Final = {"unit": 1.1, "corridor": 1.6, "lift_lobby": 1.3, "lobby": 1.4, "gym": 3.2, "hall": 1.2,
              "cowork": 1.1, "kids": 1.6, "musholla": 1.2, "office": 1.2, "basement": 1.8}
# typical dwell of one visit (min) — used by presence-lighting coverage and transit exposure
DWELL_MIN: Final = {"unit": 60.0, "corridor": 0.7, "lift_lobby": 1.0, "lobby": 3.0, "gym": 55.0, "hall": 90.0,
                    "cowork": 120.0, "kids": 50.0, "musholla": 15.0, "office": 30.0, "basement": 1.5}
# fraction of people that sit still (PIR misses them; mmWave does not)
STILL_FRAC: Final = {"unit": 0.6, "corridor": 0.0, "lift_lobby": 0.6, "lobby": 0.5, "gym": 0.1, "hall": 0.8,
                     "cowork": 0.9, "kids": 0.2, "musholla": 0.8, "office": 0.8, "basement": 0.0}
# zones that are egress paths: lights may never be fully off (safety shield)
EGRESS: Final = ("corridor", "lift_lobby", "lobby", "basement")

# --- resident states ------------------------------------------------------------------------------
RES_STATES: Final = ("home", "sleep", "away", "gym", "pool", "cowork", "musholla", "kids", "lobby")
RS = {n: i for i, n in enumerate(RES_STATES)}
N_RS: Final = len(RES_STATES)
RES_STATE_ZONE: Final = {"gym": "gym", "cowork": "cowork", "musholla": "musholla", "kids": "kids", "lobby": "lobby"}
PERSONAS: Final = ("office", "wfh", "student", "elderly", "family_kid")
PERSONA_WEIGHTS: Final = (0.35, 0.2, 0.15, 0.12, 0.18)
# Jakarta prayer times (approx., minutes of day) → musholla peaks
PRAYER_MIN: Final = (280, 720, 915, 1080, 1155)

# --- actions: 5 heads × 7 options (masked per agent type) -----------------------------------------
N_HEADS: Final = 5
N_OPT: Final = 7
AC_SP: Final = (23.0, 24.0, 25.0, 26.0, 27.0, 28.0)  # head0 options 1..6 for public zones (0 = off)
LIGHT_MODES: Final = ("off", "standby", "presence_short", "presence_long", "on_50", "on_100")
LIGHT_HOLD_MIN: Final = (0.0, 0.0, 1.0, 5.0, 0.0, 0.0)
STANDBY_LEVEL: Final = 0.1
VENT_LEVELS: Final = ("low", "med", "high")
UNIT_DR: Final = ("follow", "relax_1", "relax_2", "precool_1", "off_if_empty", "pre_arrival")
BESS_ACT: Final = (0.0, 0.5, 1.0, -0.5, -1.0)  # + charge, − discharge, fraction of rated kW
PUMP_ACT: Final = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))  # (transfer pumps on, pool pump on)
EV_LEVELS: Final = (0.0, 0.25, 0.5, 0.75, 1.0)
FLEX_LEVELS: Final = 3
ELEV_CARS: Final = (2, 3, 4)

# --- economics (docs/21 §5) — monetised multi-objective, all in Rupiah -------------------------------
# PLN B-3/TM (>200 kVA): LWBP Rp 1,035.78/kWh, WBP = K × LWBP (K ∈ [1.4, 2], 17:00–22:00).
TARIFF_LWBP_IDR: Final = 1035.78
WBP_START_MIN: Final = 17 * 60
WBP_END_MIN: Final = 22 * 60
FLAT_RESIDENT_IDR: Final = 1444.70  # re-billing tariff for residents under bulk metering
# value of comfort / service quality used *only* inside the reward (KPIs are reported separately)
LAMBDA: Final = {
    "dissat_ph": 6000.0,  # Rp per dissatisfied person-hour (ComfortNet)
    "iaq_ph": 2500.0,  # Rp per person-hour with CO2 > 1000 ppm
    "visual_ph": 4000.0,  # Rp per person-hour under-lit (< 70 % of target lux)
    "override": 4000.0,  # Rp per resident override of a DR action
    "switch": 150.0,  # Rp per equipment switch (wear, compressor starts)
    "wait_ph": 8000.0,  # Rp per person-hour waiting for lifts
    "ev_kwh": 4000.0,  # Rp per kWh of EV demand unmet at departure
    "pool_h": 20000.0,  # Rp per hour of pool filtration missing at end of day
    "tank": 50000.0,  # Rp per step with roof tank below 15 % (service risk)
    "peak_kw": 400.0,  # Rp per kW·step above contracted capacity
    "bess_kwh": 250.0,  # Rp per kWh throughput (battery degradation)
}
REWARD_SCALE: Final = 1000.0  # reward = −(Rp-equivalent) / 1000

# --- faults for FDD (model T3) -----------------------------------------------------------------------
FAULTS: Final = ("normal", "filter_clog", "refrigerant_leak", "sensor_drift", "damper_stuck", "lamp_failure")
N_FAULTS: Final = len(FAULTS)

# --- KPI names (TowerScore, docs/22 §5) ---------------------------------------------------------------
KPIS: Final = ("Cost_day", "kWh_day", "Peak_kw", "Dissat_ph_day", "IAQ_ph_day", "Visual_ph_day", "Override_day",
               "Wait_ph_day", "EV_unmet_kwh_day", "Switch_day")
TOWERSCORE_KPIS: Final = ("Cost_day", "Peak_kw", "Dissat_ph_day", "IAQ_ph_day", "Visual_ph_day", "Wait_ph_day")
