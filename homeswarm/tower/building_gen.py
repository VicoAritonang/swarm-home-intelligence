"""Procedural apartment-tower generator (docs/21 §2–3).

``reference()`` reproduces configs/tower/menara_swarm.yaml exactly; ``sample(split, rng)`` draws a
variation (floors, units/floor, unit mix, façade, plant sizing, resident population, tariff K, faults,
weather window) for the train / val / test_iid / test_ood splits. Splits use disjoint weather
(city, year) pairs and disjoint generator seeds, so evaluation is always on unseen buildings.

Zone slot layout (padded, identical for every building so batches can be vmapped):

    0 .. MAX_UNITS-1            residential units (unit u ↔ zone u)
    MAX_UNITS + 0..3            basement B2-A, B2-B, B1-A, B1-B
    MAX_UNITS + 4,5,6           lobby, GF lift lobby, office/mail
    MAX_UNITS + 7..11           hall, gym, cowork, kids, musholla   (amenity floor L1)
    MAX_UNITS + 12 + 2f, +1     corridor / lift lobby of residential floor f
    MAX_Z - 1                   building agent (no physical zone)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from homeswarm.sim import weather as wx
from homeswarm.tower import spec as S
from homeswarm.tower.types import TowerParams

CFG = Path(__file__).resolve().parents[2] / "configs" / "tower" / "menara_swarm.yaml"
RHO_CP = 1.2 * 1005.0
MAX_FLOORS = (S.MAX_PUBLIC - 12 - 1) // 2  # 21
E_MAX = 1024
H_UNIT = 2.8
f32 = np.float32

PODIUM_SLOTS = {"lobby": 4, "lift_lobby_gf": 5, "office": 6, "hall": 7, "gym": 8, "cowork": 9, "kids": 10,
                "musholla": 11}
PODIUM_TYPE = {"lobby": "lobby", "lift_lobby_gf": "lift_lobby", "office": "office", "hall": "hall", "gym": "gym",
               "cowork": "cowork", "kids": "kids", "musholla": "musholla"}
PODIUM_FLOOR = {"lobby": 0, "lift_lobby_gf": 0, "office": 0, "hall": 1, "gym": 1, "cowork": 1, "kids": 1, "musholla": 1}


def pub(i: int) -> int:
    return S.MAX_UNITS + i


def corr_slot(f: int) -> int:
    return pub(12 + 2 * f)


def ll_slot(f: int) -> int:
    return pub(13 + 2 * f)


def load_cfg() -> dict[str, Any]:
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------ resident tables
def _bump(h: int, centers: list[tuple[float, float, float]]) -> float:
    """Sum of circular Gaussian bumps (center_h, width_h, height) evaluated at hour h + 0.5."""
    x = h + 0.5
    v = 0.0
    for c, w, a in centers:
        d = min(abs(x - c), 24 - abs(x - c))
        v += a * np.exp(-0.5 * (d / w) ** 2)
    return v


def resident_tables() -> tuple[np.ndarray, np.ndarray]:
    """Hourly transition rates (per hour). Hub-and-spoke: every trip starts and ends at home.

    Calibrated so that an office persona is away ≈ 10 h on weekdays, residents sleep ≈ 7.5 h,
    gyms peak at 06:00 and 19:00, food couriers peak at lunch/dinner (docs/21 §3.3)."""
    P, St = len(S.PERSONAS), S.N_RS
    r_out = np.zeros((P, 24, 2, St), f32)
    r_back = np.zeros((P, 24, 2, St), f32)
    rs = S.RS
    bed = {"office": 22.8, "wfh": 23.5, "student": 1.0, "elderly": 21.3, "family_kid": 22.3}
    wake = {"office": 5.5, "wfh": 7.0, "student": 8.5, "elderly": 5.0, "family_kid": 5.8}
    for pi, name in enumerate(S.PERSONAS):
        for wk in (0, 1):
            for h in range(24):
                ro = r_out[pi, h, wk]
                rb = r_back[pi, h, wk]
                ro[rs["sleep"]] = _bump(h, [(bed[name], 0.9, 3.0)]) + (0.4 if name == "elderly" and h in (13, 14) else 0)
                rb[rs["sleep"]] = _bump(h, [(wake[name] + (1.2 if wk else 0), 0.8, 3.0)]) + (2.0 if name == "elderly" and h in (14, 15) else 0)
                if name == "office" and not wk:
                    ro[rs["away"]] = _bump(h, [(6.8, 0.8, 1.6)]) + 0.05
                    rb[rs["away"]] = _bump(h, [(18.5, 1.3, 0.9)]) + 0.03
                elif name == "family_kid" and not wk:
                    ro[rs["away"]] = _bump(h, [(6.3, 0.7, 1.2), (16.0, 2.0, 0.1)]) + 0.04
                    rb[rs["away"]] = _bump(h, [(17.5, 1.5, 0.7), (13.0, 1.0, 0.2)]) + 0.05
                elif name == "student" and not wk:
                    ro[rs["away"]] = _bump(h, [(9.5, 1.5, 0.5), (19.0, 1.5, 0.15)])
                    rb[rs["away"]] = _bump(h, [(15.5, 2.5, 0.45), (22.5, 1.2, 0.5)]) + 0.05
                else:  # errands / weekend outings
                    ro[rs["away"]] = _bump(h, [(10.0, 2.0, 0.18), (18.5, 1.5, 0.12)]) * (1.4 if wk else 1.0)
                    rb[rs["away"]] = 0.33  # ≈ 3 h trips
                g = {"office": 1.0, "wfh": 0.8, "student": 1.3, "elderly": 0.35, "family_kid": 0.6}[name]
                ro[rs["gym"]] = g * _bump(h, [(5.8, 0.8, 0.07), (19.2, 1.2, 0.07)]) * (1.2 if wk else 1.0)
                rb[rs["gym"]] = 60.0 / 55.0
                pl = {"family_kid": 2.0, "student": 1.0}.get(name, 0.6)
                ro[rs["pool"]] = pl * (_bump(h, [(9.0, 1.5, 0.08), (16.5, 1.5, 0.08)]) if wk else _bump(h, [(17.0, 1.2, 0.03)]))
                rb[rs["pool"]] = 1.0
                cw = {"wfh": 0.25, "student": 0.12}.get(name, 0.02)
                ro[rs["cowork"]] = cw * (_bump(h, [(9.5, 1.5, 1.0), (14.0, 2.0, 0.8)]) if not wk else _bump(h, [(11, 2, 0.3)]))
                rb[rs["cowork"]] = 60.0 / 150.0
                ro[rs["kids"]] = (0.18 if name == "family_kid" else 0.0) * _bump(h, [(16.5, 1.5, 1.0), (10.0, 1.5, 0.8 if wk else 0.0)])
                rb[rs["kids"]] = 1.0
                ro[rs["lobby"]] = 0.02 + _bump(h, [(12.2, 0.8, 0.10), (19.0, 1.0, 0.12)])  # courier pick-ups
                rb[rs["lobby"]] = 60.0 / 8.0
                rb[rs["musholla"]] = 60.0 / 15.0  # musholla out-rate is time-of-day driven (prayers) in env
    return r_out, r_back


# ------------------------------------------------------------------------------------ building
def _empty() -> dict[str, np.ndarray]:
    Z, U, R, K, V = S.MAX_Z, S.MAX_UNITS, S.RES_PER_UNIT, S.K_NB, S.MAX_EV
    z_f = lambda v=0.0: np.full(Z, v, f32)  # noqa: E731
    return {
        "zmask": np.zeros(Z, bool), "amask": np.zeros(Z, bool), "ztype": np.zeros(Z, np.int32),
        "floor": np.zeros(Z, np.int32), "area": z_f(1.0), "vol": z_f(1.0), "nb_idx": -np.ones((Z, K), np.int32),
        "floor_ll": -np.ones(Z, np.int32), "floor_corr": -np.ones(Z, np.int32), "peer": np.zeros(Z, np.int32),
        "c_air": z_f(1e9), "c_mass": z_f(1e9), "ua_am": z_f(), "ua_ao": z_f(), "infil_ach": z_f(),
        "win_area": np.zeros((Z, 2), f32), "win_orient": np.zeros((Z, 2), np.int32), "shgc": z_f(0.5),
        "k_dl": z_f(), "ground_coupled": np.zeros(Z, bool),
        "has_ac": np.zeros(Z, bool), "ac_cap_w": z_f(), "ac_cop": z_f(3.0), "ac_inverter": np.zeros(Z, bool),
        "lamp_w": z_f(), "lux_full": z_f(), "lux_target": z_f(), "vent_ach": np.zeros((Z, 3), f32),
        "vent_qmax": z_f(), "sfp_kw": z_f(1.5), "has_counter": np.zeros(Z, bool), "pir_only": np.zeros(Z, bool),
        "met": z_f(1.1), "dwell": z_f(1.0), "still": z_f(), "egress": np.zeros(Z, bool),
        "rmask": np.zeros((U, R), bool), "persona": np.zeros((U, R), np.int32), "religious": np.zeros((U, R), f32),
        "has_car": np.zeros((U, R), bool), "t_pref": np.full(U, 24.0, f32), "ac_tol": np.ones(U, f32),
        "leave_on": np.zeros(U, f32),
        "night_ac": np.zeros(U, f32), "opt_in": np.zeros(U, bool), "has_unit_sensor": np.zeros(U, bool),
        "ev_mask": np.zeros(V, bool), "ev_arr_mu": np.full(V, 1140.0, f32), "ev_dep_mu": np.full(V, 450.0, f32),
        "ev_need_mu": np.full(V, 15.0, f32),
        "fault_type": np.zeros(Z, np.int32), "fault_start": np.full(Z, 10**6, np.int32),
        "fault_ramp": np.full(Z, 288, np.int32), "fault_sign": np.ones(Z, f32),
    }


def _thermal(a, z, area, height, win, orient, rng, u_wall=2.5, shgc=0.6, exposed_wall_m=None, roof=False):
    vol = area * height
    a["area"][z], a["vol"][z] = area, vol
    a["c_air"][z] = rng.uniform(4, 7) * RHO_CP * vol
    a["c_mass"][z] = rng.uniform(1.2e5, 2.5e5) * area
    ach = rng.uniform(0.3, 0.8)
    a["infil_ach"][z] = ach
    win_tot = float(sum(win))
    wall_m = exposed_wall_m if exposed_wall_m is not None else np.sqrt(area)
    a_wall = max(wall_m * height - win_tot, 0.0)
    a["ua_ao"][z] = u_wall * a_wall + 5.8 * win_tot + (1.2 * area if roof else 0.0) + RHO_CP * vol * ach / 3600
    a["ua_am"][z] = rng.uniform(4, 7) * 2.5 * area
    a["win_area"][z] = win
    a["win_orient"][z] = orient
    a["shgc"][z] = shgc
    a["k_dl"][z] = rng.uniform(5, 10)


def _equip(a, z, zt: str, area, rng, cap_w_m2=150.0, ac=True):
    a["ztype"][z] = S.TZ[zt]
    a["zmask"][z] = True
    a["has_ac"][z] = ac
    a["ac_cap_w"][z] = cap_w_m2 * area if ac else 0.0
    a["ac_cop"][z] = rng.uniform(2.8, 3.6)
    a["ac_inverter"][z] = rng.random() < (0.7 if zt != "unit" else 0.55)
    a["lamp_w"][z] = S.LPD_W_M2[zt] * area
    a["lux_full"][z] = S.LPD_W_M2[zt] * S.LUX_PER_W_M2
    a["lux_target"][z] = S.LUX_TARGET[zt]
    a["met"][z] = S.MET[zt]
    a["dwell"][z] = S.DWELL_MIN[zt]
    a["still"][z] = S.STILL_FRAC[zt]
    a["egress"][z] = zt in S.EGRESS


def build(cfg: dict[str, Any], rng: np.random.Generator, split: str = "train", days: int = 2,
          reference: bool = False, overrides: dict[str, Any] | None = None, fault_rate: float = 0.03) -> TowerParams:
    a = _empty()
    jit = (lambda lo, hi: 0.5 * (lo + hi)) if reference else (lambda lo, hi: rng.uniform(lo, hi))  # noqa: E731
    F = int(cfg["residential_floors"]) if reference else int(rng.integers(10, MAX_FLOORS))
    upf = int(cfg["units_per_floor"]) if reference else int(rng.choice([6, 8, 10]))
    F = min(F, S.MAX_UNITS // upf, MAX_FLOORS)
    n_units = F * upf
    corridor_ac = bool(cfg["corridor_ac"]) if reference else bool(rng.random() < 0.75)
    n_peer_floor_groups = int(cfg["peers"]) - 2
    floors_per_peer = int(np.ceil(F / n_peer_floor_groups))
    edges: list[tuple[int, int, float]] = []
    mix = cfg["unit_mix"]
    names = list(mix)
    shares = np.asarray([mix[k][1] for k in names], float)
    if not reference:
        shares = rng.dirichlet(shares * 20)
    rcfg = cfg["residents"]
    r_tab_out, r_tab_back = resident_tables()

    # ------------------------------------------------------------ residential floors
    for f in range(F):
        fl = 2 + f
        cz, lz = corr_slot(f), ll_slot(f)
        peer = 2 + f // floors_per_peer
        side_len = upf // 2
        for i in range(upf):
            u = f * upf + i
            kind = names[int(rng.choice(len(names), p=shares))] if not reference else names[
                int(np.searchsorted(np.cumsum(shares), ((i * 7 + f * 3) % 20 + 0.5) / 20))]
            area = float(mix[kind][0]) * jit(0.9, 1.1)
            south = i >= side_len
            pos = i - side_len if south else i
            end = pos in (0, side_len - 1)
            orient = [2 if south else 0, (1 if pos == side_len - 1 else 3) if end else (2 if south else 0)]
            front = np.sqrt(area) * 1.0
            win = [0.35 * front * H_UNIT, (0.15 * np.sqrt(area) * H_UNIT) if end else 0.0]
            _thermal(a, u, area, H_UNIT, win, orient, rng, u_wall=jit(2.0, 3.0), shgc=jit(0.45, 0.75),
                     exposed_wall_m=front + (np.sqrt(area) if end else 0.0), roof=(f == F - 1))
            _equip(a, u, "unit", area, rng, cap_w_m2=jit(120, 170))
            a["lamp_w"][u] = 0.0  # unit lighting belongs to residents (not modelled)
            a["floor"][u], a["peer"][u] = fl, peer
            a["floor_ll"][u], a["floor_corr"][u] = lz, cz
            nmin, nmax = int(mix[kind][2]), int(mix[kind][3])
            n_res = int(rng.integers(nmin, nmax + 1))
            a["rmask"][u, :n_res] = True
            fam = n_res >= 3 and rng.random() < 0.7
            for r in range(n_res):
                a["persona"][u, r] = S.PERSONAS.index("family_kid") if fam else int(
                    rng.choice(len(S.PERSONAS), p=S.PERSONA_WEIGHTS))
                a["religious"][u, r] = rng.beta(1.2, 2.0)
                a["has_car"][u, r] = (r == 0) and rng.random() < rcfg["car_share"]
            a["t_pref"][u] = np.clip(rng.normal(rcfg["t_pref_mu"], rcfg["t_pref_sd"]), 20.0, 27.0)
            a["ac_tol"][u] = rng.uniform(0.5, 2.5)
            a["leave_on"][u] = rng.beta(1.0, 1.0 / rcfg["leave_on_mean"] - 1.0)
            a["night_ac"][u] = float(rng.random() < rcfg["night_ac_mean"])
            a["opt_in"][u] = rng.random() < rcfg["opt_in_frac"]
            a["has_unit_sensor"][u] = a["opt_in"][u] or rng.random() < (rcfg["unit_sensor_frac"] - rcfg["opt_in_frac"]) / (1 - rcfg["opt_in_frac"])
            a["amask"][u] = a["opt_in"][u]
            # neighbours (obs) + thermal edges
            nbs = []
            if pos > 0:
                nbs.append(u - 1)
                edges.append((u, u - 1, 2.0 * H_UNIT * np.sqrt(area)))  # party wall U≈2
            if pos < side_len - 1:
                nbs.append(u + 1)
            if f > 0:
                nbs.append(u - upf)
                edges.append((u, u - upf, 1.0 * area))  # slab
            if f < F - 1:
                nbs.append(u + upf)
            nbs.append(cz)
            edges.append((u, cz, 2.5 * 2.2 * 2.0 + 1.5 * np.sqrt(area) * H_UNIT))  # door + wall
            a["nb_idx"][u, : len(nbs)] = nbs[: S.K_NB]
        # corridor + lift lobby
        c_area = upf * 9.0 * jit(0.9, 1.1)
        _thermal(a, cz, c_area, H_UNIT, [4.0, 4.0], [1, 3], rng, exposed_wall_m=6.0, roof=(f == F - 1))
        _equip(a, cz, "corridor", c_area, rng, cap_w_m2=110.0, ac=corridor_ac)
        _thermal(a, lz, 30.0, H_UNIT, [0.0, 0.0], [0, 0], rng, exposed_wall_m=0.0, roof=(f == F - 1))
        _equip(a, lz, "lift_lobby", 30.0, rng, cap_w_m2=150.0)
        for z in (cz, lz):
            a["floor"][z], a["peer"][z], a["amask"][z] = fl, peer, True
            a["floor_ll"][z], a["floor_corr"][z] = lz, cz
            a["pir_only"][z] = rng.random() < 0.5  # legacy PIR vs mmWave retrofit
            a["vent_ach"][z] = [0.3, 1.0, 2.0]
        edges.append((cz, lz, 60.0))
        a["nb_idx"][cz, :3] = [lz, corr_slot(f - 1) if f > 0 else -1, corr_slot(f + 1) if f < F - 1 else -1]
        a["nb_idx"][lz, :3] = [cz, ll_slot(f - 1) if f > 0 else -1, ll_slot(f + 1) if f < F - 1 else -1]
        if f > 0:
            edges.append((cz, corr_slot(f - 1), 1.0 * c_area))
            edges.append((lz, ll_slot(f - 1), 30.0))

    # ------------------------------------------------------------ podium
    pod = cfg["podium"]
    for name, slot in PODIUM_SLOTS.items():
        z = pub(slot)
        area, height, win = pod[name]
        area = float(area) * jit(0.85, 1.15)
        win = [float(w) * jit(0.7, 1.3) for w in win]
        zt = PODIUM_TYPE[name]
        _thermal(a, z, area, float(height), win, [3, 2], rng, u_wall=2.5, shgc=jit(0.35, 0.55),
                 exposed_wall_m=np.sqrt(area) * (2.0 if zt == "lobby" else 1.0), roof=(zt in ("hall", "gym")))
        _equip(a, z, zt, area, rng, cap_w_m2={"lobby": 230.0, "hall": 200.0, "gym": 210.0}.get(zt, 160.0))
        a["floor"][z], a["peer"][z], a["amask"][z] = PODIUM_FLOOR[name], (0 if PODIUM_FLOOR[name] == 0 else 1), True
        a["has_counter"][z] = zt in ("lobby", "hall", "gym", "cowork", "kids", "musholla")
        # outdoor-air ACH per level; hall/gym sized for ≈7.5 L/s per person at design occupancy
        a["vent_ach"][z] = {"hall": [0.5, 2.0, 6.0], "gym": [0.5, 2.0, 4.0]}.get(zt, [0.3, 1.0, 2.0])
        a["floor_ll"][z] = pub(5)
    a["nb_idx"][pub(4), :3] = [pub(5), pub(6), pub(7)]
    a["nb_idx"][pub(5), :2] = [pub(4), ll_slot(0)]
    for s_ in range(7, 12):
        a["nb_idx"][pub(s_), :2] = [pub(4), pub(5)]
    edges += [(pub(4), pub(5), 120.0), (pub(4), pub(6), 60.0), (pub(7), pub(8), 40.0), (pub(8), pub(9), 40.0),
              (pub(9), pub(10), 30.0), (pub(10), pub(11), 30.0)]

    # ------------------------------------------------------------ basement (no AC; CO-controlled exhaust)
    bcfg = cfg["basement"]
    for i in range(int(bcfg["levels"]) * int(bcfg["zones_per_level"])):
        z = pub(i)
        area = float(bcfg["area_per_zone"]) * jit(0.8, 1.2)
        _thermal(a, z, area, 3.0, [0.0, 0.0], [0, 0], rng, exposed_wall_m=np.sqrt(area))
        _equip(a, z, "basement", area, rng, ac=False)
        a["ground_coupled"][z] = True
        a["floor"][z], a["peer"][z], a["amask"][z] = -2 + i // 2, 0, True
        a["vent_ach"][z] = [1.0, 3.0, 6.0]
        a["sfp_kw"][z] = 2.0
        a["pir_only"][z] = rng.random() < 0.5
        a["nb_idx"][z, 0] = pub(i ^ 1)
        a["floor_ll"][z] = pub(5)
    for z in range(S.MAX_Z):
        if a["zmask"][z]:
            a["vent_qmax"][z] = a["vent_ach"][z, 2] * a["vol"][z] / 3600.0
    a["amask"][S.BUILDING_SLOT] = True
    a["ztype"][S.BUILDING_SLOT] = S.N_ZT  # building agent type id
    a["peer"][S.BUILDING_SLOT] = 0

    # ------------------------------------------------------------ edges → padded arrays
    e = np.zeros((E_MAX, 3), f32)
    for k, (i, j, ua) in enumerate(edges[:E_MAX]):
        e[k] = (i, j, ua)

    # ------------------------------------------------------------ calendar, EVs, plant
    plant = cfg["plant"]
    n_ev = min(int(plant["ev_chargers"] * (1 if reference else rng.uniform(0.5, 1.6))), S.MAX_EV)
    a["ev_mask"][:n_ev] = True
    a["ev_arr_mu"][:n_ev] = rng.normal(19 * 60, 75, n_ev)
    a["ev_dep_mu"][:n_ev] = rng.normal(7 * 60 + 30, 40, n_ev)
    a["ev_need_mu"][:n_ev] = rng.uniform(5, 15, n_ev)  # ≈ 30–90 km/day

    win, lat, lon, doy0, label = wx.sample_window(split, rng, days)
    start_dow = int(rng.integers(0, 7))
    ev_s, ev_e, ev_n = -np.ones(S.MAX_EVENTS, np.int32), -np.ones(S.MAX_EVENTS, np.int32), np.zeros(S.MAX_EVENTS, f32)
    k = 0
    for d in range(days):
        weekend = (start_dow + d) % 7 >= 5
        if k < S.MAX_EVENTS and rng.random() < (0.6 if weekend else 0.3):
            if weekend:
                start_h = float(rng.choice([10.0, 18.0]))
                dur_h, n = 4.0, rng.uniform(80, 200)
            else:
                start_h, dur_h, n = 19.0, 2.0, rng.uniform(20, 60)
            ev_s[k] = int((d * 24 + start_h) * 12)
            ev_e[k] = int(ev_s[k] + dur_h * 12)
            ev_n[k] = n
            k += 1
    courier = np.array([_bump(h, [(12.0, 1.0, 6.0), (19.0, 1.3, 7.0), (15.0, 3.0, 1.5)]) + 0.3 for h in range(24)], f32)

    # ------------------------------------------------------------ faults (FDD, docs/22 §T3)
    for z in range(S.MAX_UNITS, S.MAX_Z - 1):
        if a["zmask"][z] and rng.random() < min(fault_rate * days, 0.9):
            zt = S.ZONE_TYPES[a["ztype"][z]]
            options = [5] + ([1, 2, 3] if a["has_ac"][z] else [3]) + ([4] if zt != "basement" else [])
            a["fault_type"][z] = int(rng.choice(options))
            a["fault_start"][z] = int(rng.integers(0, days * S.STEPS_PER_DAY))
            a["fault_ramp"][z] = int(rng.integers(S.STEPS_PER_DAY // 4, S.STEPS_PER_DAY * 2))
            a["fault_sign"][z] = float(rng.choice([-1.0, 1.0]))

    contract_kw = plant["contract_kva"] * plant["power_factor"] * (n_units / 200.0 if not reference else 1.0)
    contract_kw *= 1.0 if reference else rng.uniform(0.9, 1.15)
    p = dict(
        **{k: v for k, v in a.items()},
        edge_i=e[:, 0].astype(np.int32), edge_j=e[:, 1].astype(np.int32), edge_ua=e[:, 2],
        r_out=r_tab_out, r_back=r_tab_back,
        event_start=ev_s, event_end=ev_e, event_n=ev_n, courier_rate=courier,
        weather=win.astype(f32), latitude=f32(lat), longitude=f32(lon), day_of_year0=np.int32(doy0),
        start_dow=np.int32(start_dow), t_ground=f32(28.0),
        k_wbp=f32(plant["k_wbp"] if reference else rng.uniform(1.4, 2.0)), contract_kw=f32(contract_kw),
        base_kw=f32(plant["base_kw"] * jit(0.7, 1.3)), pv_kwp=f32(plant["pv_kwp"] * jit(0.4, 1.5)),
        bess_kwh=f32(plant["bess_kwh"] * jit(0.5, 1.5)), bess_kw=f32(plant["bess_kw"] * jit(0.5, 1.5)),
        ev_kw=f32(plant["ev_kw"]), pump_kw=f32(plant["pump_kw"]), pump_m3_step=f32(plant["pump_m3h"] / 12.0),
        tank_m3=f32(plant["roof_tank_m3"] * (n_units / 200.0 if not reference else 1.0) * jit(0.8, 1.3)),
        water_lpm=f32(plant["water_lpd"] / (14 * 60.0)), pool_kw=f32(plant["pool_pump_kw"]),
        pool_steps_req=np.int32(plant["pool_hours"] * 12), n_cars=np.int32(plant["elevators"]),
        elev_standby_kw=f32(plant["elevator_standby_kw"]), elev_trip_kwh=f32(plant["elevator_trip_kwh"]),
        p_loss=f32(0.02), crash_peer=np.int32(-1), crash_sched=np.array([-1, -1], np.int32),
        episode_steps=np.int32(days * S.STEPS_PER_DAY), alpha=f32(0.8),
    )
    p["n_cars"] = np.int32(min(4, max(2, int(round(F / 5)) if not reference else 4)))
    del label
    if overrides:
        p.update(overrides)
    return TowerParams(**{k: np.asarray(p[k]) for k in TowerParams._fields})


SPLIT_SEED = {"train": 0, "val": 10_000, "test_iid": 20_000, "test_ood": 30_000}


def reference(split: str = "test_iid", days: int = 7, seed: int = 0) -> TowerParams:
    return build(load_cfg(), np.random.default_rng(SPLIT_SEED[split] + 777 + seed), split, days, reference=True)


def batch(split: str, n: int, days: int = 2, start: int = 0, overrides: dict | None = None,
          fault_rate: float = 0.03) -> TowerParams:
    cfg = load_cfg()
    ps = [build(cfg, np.random.default_rng(SPLIT_SEED[split] + start + i), split, days, overrides=overrides,
                fault_rate=fault_rate) for i in range(n)]
    return stack(ps)


def stack(ps: list[TowerParams]) -> TowerParams:
    return TowerParams(*[np.stack(x) for x in zip(*ps, strict=True)])


def replace(p: TowerParams, **kw: Any) -> TowerParams:
    """Broadcast scalar/array overrides over a (possibly batched) TowerParams."""
    out = {}
    for k, v in kw.items():
        cur = getattr(p, k)
        out[k] = np.broadcast_to(np.asarray(v, dtype=np.asarray(cur).dtype), np.shape(cur)).copy()
    return p._replace(**out)
