"""Procedural house generator + presets (docs/04 §3.1, docs/15 §2, §9).

Produces :class:`~homeswarm.sim.types.EnvParams` with numpy arrays padded to MAX_ZONES etc.
``generate(split, idx)`` is deterministic in ``(master_seed, split, idx)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from homeswarm.core import placement
from homeswarm.core.constants import (
    ACT,
    ACTIVITIES,
    ACTIVITY_ZONE_TYPE,
    DC,
    DEFAULT_W,
    MAX_DEV_PER_ZONE,
    MAX_NEIGHBORS,
    MAX_OCC,
    MAX_PEERS,
    MAX_ZONES,
    PERSONA_WEIGHTS,
    PERSONAS,
    ZT,
)
from homeswarm.core.devices import load_devices
from homeswarm.sim import weather as wx
from homeswarm.sim.occupants import load_tables
from homeswarm.sim.types import EnvParams

ROOT = Path(__file__).resolve().parents[2]
RHO_CP = 1206.0  # J/m³K
SPLIT_SEED_BASE = {"train": 0, "val": 10000, "test_iid": 20000, "test_ood": 30000}
ORIENT = {"N": 0, "E": 1, "S": 2, "W": 3}
PEERS = {"peer_a": 2.0, "peer_b": 1.5, "peer_c": 1.0}
APPLIANCES = ("tv", "rice_cooker", "fridge", "dispenser", "water_heater", "washer", "ac_monitor")
PRICE_BASE_IDR = 1444.70  # PLN R-1 tariff per kWh — configurable, do not treat as current (docs/13 §1.6)


@dataclass
class HouseMeta:
    name: str
    split: str
    seed: int
    template: str
    zone_ids: list[str]
    zone_types: list[str]
    adjacency: list[tuple[int, int]]
    device_ids: list[list[str]]
    personas: list[str]
    weather_label: str
    sensor_density: str
    extra: dict[str, Any] = field(default_factory=dict)


# (type, area range) per template. Train uses 3–6 zones, OOD 7–8 zones (docs/15 §2).
TEMPLATES: dict[str, list[tuple[str, tuple[float, float]]]] = {
    "apt_studio": [("living", (18, 26)), ("kitchen", (4, 6)), ("bathroom", (3, 4))],
    "tipe36": [
        ("living", (12, 16)),
        ("bedroom", (9, 10)),
        ("bedroom", (7, 9)),
        ("kitchen", (4.5, 6)),
        ("bathroom", (3, 4)),
    ],
    "apt_2br": [
        ("living", (14, 20)),
        ("bedroom", (9, 12)),
        ("bedroom", (8, 10)),
        ("kitchen", (5, 7)),
        ("bathroom", (3, 5)),
    ],
    "tipe45": [
        ("living", (14, 18)),
        ("bedroom", (9, 12)),
        ("bedroom", (9, 10)),
        ("kitchen", (6, 8)),
        ("bathroom", (3, 4)),
        ("corridor", (3, 5)),
    ],
    "tipe70": [
        ("living", (18, 25)),
        ("bedroom", (12, 16)),
        ("bedroom", (9, 12)),
        ("bedroom", (9, 10)),
        ("kitchen", (8, 12)),
        ("bathroom", (4, 6)),
        ("corridor", (4, 6)),
    ],
}
SPLIT_TEMPLATES = {
    "train": ["apt_studio", "tipe36", "apt_2br", "tipe45"],
    "val": ["tipe36", "apt_2br", "tipe45"],
    "test_iid": ["apt_studio", "tipe36", "apt_2br", "tipe45"],
    "test_ood": ["tipe70"],
}


def _adjacency(types: list[str]) -> list[tuple[int, int]]:
    living = types.index("living")
    corr = types.index("corridor") if "corridor" in types else -1
    edges = []
    for i, t in enumerate(types):
        if i == living:
            continue
        if corr >= 0 and t in ("bedroom", "bathroom") and i != corr:
            edges.append((i, corr))
        elif i == corr:
            edges.append((i, living))
        else:
            edges.append((i, living))
    return edges


def _tariff(kind: str) -> np.ndarray:
    m = np.ones(24, dtype=np.float32)
    if kind == "tou":
        m[[22, 23, 0, 1, 2, 3, 4, 5]] = 0.7
        m[17:22] = 1.6
    return m


def _empty() -> dict[str, np.ndarray]:
    Z, D, O, N, P = MAX_ZONES, MAX_DEV_PER_ZONE, MAX_OCC, MAX_NEIGHBORS, MAX_PEERS
    f32 = np.float32
    return {
        "zone_mask": np.zeros(Z, bool),
        "zone_type": np.zeros(Z, np.int32),
        "area_m2": np.ones(Z, f32),
        "volume_m3": np.ones(Z, f32),
        "neighbors": -np.ones((Z, N), np.int32),
        "adj_ua": np.zeros((Z, Z), f32),
        "c_air": np.full(Z, 1e9, f32),
        "c_mass": np.full(Z, 1e9, f32),
        "ua_am": np.zeros(Z, f32),
        "ua_ao": np.zeros(Z, f32),
        "ach": np.zeros(Z, f32),
        "win_area": np.zeros((Z, 2), f32),
        "win_orient": np.zeros((Z, 2), np.int32),
        "shgc": np.zeros(Z, f32),
        "tau_curtain": np.zeros(Z, f32),
        "k_daylight": np.zeros(Z, f32),
        "fixed_curtain": np.zeros(Z, f32),
        "dev_class": np.zeros((Z, D), np.int32),
        "lamp_lm": np.zeros((Z, D), f32),
        "lamp_uf": np.zeros(Z, f32),
        "ac_cap_w": np.zeros((Z, D), f32),
        "ac_cop": np.full((Z, D), 3.0, f32),
        "ac_inverter": np.zeros((Z, D), bool),
        "ac_metered": np.zeros((Z, D), bool),
        "fan_w": np.zeros((Z, D), f32),
        "plug_kind": -np.ones((Z, D), np.int32),
        "has_pir": np.zeros(Z, bool),
        "has_mmwave": np.zeros(Z, bool),
        "has_temp": np.zeros(Z, bool),
        "has_lux": np.zeros(Z, bool),
        "occ_mask": np.zeros(O, bool),
        "persona": np.zeros(O, np.int32),
        "act_zone": -np.ones((O, len(ACTIVITIES)), np.int32),
        "t_pref": np.full(O, 25.5, f32),
        "band": np.ones(O, f32),
        "lux_mult": np.ones(O, f32),
        "beta_ov": np.full(O, 2.5, f32),
        "p_noise_ov": np.zeros(O, f32),
        "rank": np.zeros((Z, P), np.int32),
    }


def _thermal_zone(rng: np.random.Generator, a: dict, z: int, area: float, height: float, windows: list) -> None:
    vol = area * height
    a["area_m2"][z] = area
    a["volume_m3"][z] = vol
    a["c_air"][z] = rng.uniform(3, 8) * RHO_CP * vol
    a["c_mass"][z] = np.clip(rng.uniform(2e6, 15e6) * area / 15.0, 1.5e6, 15e6)
    ach = rng.uniform(0.5, 3.0)
    a["ach"][z] = ach
    u_wall = rng.uniform(1.5, 3.0)
    u_roof = rng.uniform(0.8, 3.0)
    ext_frac = rng.uniform(0.3, 0.7)
    a_wall = 4 * math.sqrt(area) * height * ext_frac
    win_total = 0.0
    for k, w in enumerate(windows[:2]):
        a["win_area"][z, k] = w[0]
        a["win_orient"][z, k] = w[1]
        win_total += w[0]
    a["ua_ao"][z] = u_wall * max(a_wall - win_total, 1.0) + 5.8 * win_total + 0.4 * u_roof * area + RHO_CP * vol * ach / 3600
    a_int = 2 * area + 4 * math.sqrt(area) * height
    a["ua_am"][z] = rng.uniform(3, 8) * a_int
    a["shgc"][z] = rng.uniform(0.5, 0.8)
    a["tau_curtain"][z] = rng.uniform(0.4, 0.8)
    a["k_daylight"][z] = rng.uniform(5, 12)
    a["fixed_curtain"][z] = rng.uniform(0.0, 0.6)


def _occupant_prefs(rng: np.random.Generator, a: dict, o: int, persona: str) -> None:
    a["occ_mask"][o] = True
    a["persona"][o] = PERSONAS.index(persona)
    t = rng.normal(25.5, 1.0)
    if persona == "elderly":
        t += 0.7  # sensitive to cold
    a["t_pref"][o] = np.clip(t, 23, 28)
    a["band"][o] = rng.uniform(0.8, 2.0)
    a["lux_mult"][o] = np.exp(rng.normal(0, 0.3))
    a["beta_ov"][o] = rng.uniform(1.5, 4.0)
    a["p_noise_ov"][o] = rng.uniform(0.005, 0.02) / 60.0


def _assign_activity_zones(a: dict, types: list[str], personas: list[str], rng: np.random.Generator) -> None:
    bedrooms = [i for i, t in enumerate(types) if t == "bedroom"]
    living = types.index("living")

    def first(t: str) -> int:
        return types.index(t) if t in types else living

    for o, persona in enumerate(personas):
        if bedrooms:
            # couples share the first bedroom, kids/others take the next ones
            bed = bedrooms[min(o // 2 if persona != "family_kid" or o < 2 else 1 + (o - 2), len(bedrooms) - 1)]
        else:
            bed = living
        for act, zt in ACTIVITY_ZONE_TYPE.items():
            ai = ACT[act]
            if zt is None:
                a["act_zone"][o, ai] = -1
            elif zt == "bedroom":
                a["act_zone"][o, ai] = bed
            else:
                a["act_zone"][o, ai] = first(zt)
        if persona == "wfh" and rng.random() < 0.5:
            a["act_zone"][o, ACT["work_study"]] = living


def _finish(a: dict, types: list[str], edges: list[tuple[int, int]], rng: np.random.Generator,
            zone_ids: list[str], *, door_p: tuple[float, float] = (0.3, 0.9), heights: list[float]) -> None:
    n = len(types)
    a["zone_mask"][:n] = True
    a["zone_type"][:n] = [ZT[t] for t in types]
    nb: list[list[int]] = [[] for _ in range(n)]
    for i, j in edges:
        nb[i].append(j)
        nb[j].append(i)
        shared = min(math.sqrt(a["area_m2"][i]), math.sqrt(a["area_m2"][j])) * min(heights[i], heights[j])
        ua = rng.uniform(2, 4) * shared * (1 + 10 * rng.uniform(*door_p))
        a["adj_ua"][i, j] = a["adj_ua"][j, i] = ua
    for i in range(n):
        for k, j in enumerate(sorted(nb[i])[:MAX_NEIGHBORS]):
            a["neighbors"][i, k] = j
    for i, zid in enumerate(zone_ids):
        order = placement.rank(f"room:{zid}", PEERS)
        a["rank"][i] = [list(PEERS).index(p) for p in order]


def _scalars(rng: np.random.Generator, split: str, days: int, tariff: str, p_cap: float,
             t_offset: float = 0.0) -> tuple[dict, str]:
    w, lat, lon, doy, label = wx.sample_window(split, rng, days, t_offset)
    trans, mu, sig, _src = load_tables()
    s = {
        "corridor_idx": np.int32(-1),
        "trans": trans,
        "dur_mu": mu,
        "dur_sigma": sig,
        "weather": w,
        "latitude": np.float32(lat),
        "longitude": np.float32(lon),
        "day_of_year0": np.int32(doy),
        "tariff_mult": _tariff(tariff),
        "price_base": np.float32(PRICE_BASE_IDR),
        "p_cap_w": np.float32(p_cap),
        "deferrable_w": np.array([1500.0, 400.0], np.float32),
        "deferrable_dur": np.array([45.0, 60.0], np.float32),
        "deferrable_release": np.array([0.0, 7 * 60.0], np.float32),
        "deferrable_deadline": np.array([5.5 * 60, 20 * 60.0], np.float32),
        "n_peers": np.int32(3),
        "arch": np.int32(0),
        "map_mode": np.int32(2),
        "map_half_life_s": np.float32(300.0),
        "p_loss": np.float32(0.02),
        "crash_rate_day": np.float32(0.05),
        "crash_sched": -np.ones((MAX_PEERS, 2), np.int32),
        "partition_sched": -np.ones(2, np.int32),
        "peer_group": np.zeros(MAX_PEERS, np.int32),
        "sensor_dropout_p": np.float32(0.01),
        "pir_stuck_zone": np.int32(-1),
        "pir_stuck_sched": -np.ones(2, np.int32),
        "door_open_sched": -np.ones(2, np.int32),
        "t_out_offset": np.float32(0.0),
        "guests": np.int32(0),
        "guest_sched": -np.ones(2, np.int32),
        "episode_steps": np.int32(days * 1440),
        "reward_w": np.asarray(DEFAULT_W, np.float32),
        "alpha": np.float32(0.5),
        "w_peak": np.float32(1.0),
        "fault_training": np.bool_(True),
    }
    return s, label


def generate(split: str = "train", idx: int = 0, days: int = 7, master_seed: int = 0,
             n_zones: tuple[int, int] | None = None, tariff: str | None = None) -> tuple[EnvParams, HouseMeta]:
    seed = master_seed * 1_000_003 + SPLIT_SEED_BASE[split] + idx
    rng = np.random.default_rng(seed)
    tmpl = SPLIT_TEMPLATES[split][rng.integers(len(SPLIT_TEMPLATES[split]))]
    zones = list(TEMPLATES[tmpl])
    if split == "test_ood" and rng.random() < 0.5:
        zones.append(("bedroom", (9, 12)))  # 8 zones
    if split in ("train", "val", "test_iid") and len(zones) >= 5 and rng.random() < 0.3:
        zones.pop(2)  # drop second bedroom → 4–5 zones
    if n_zones is not None:
        lo, hi = n_zones
        while len(zones) > hi and any(t == "bedroom" for t, _ in zones[2:]):
            zones.pop(max(i for i, (t, _) in enumerate(zones) if t == "bedroom"))
        if len(zones) < lo:
            raise ValueError(f"template {tmpl} cannot produce {lo} zones")
    types = [t for t, _ in zones]
    a = _empty()
    heights = []
    for z, (t, (lo_a, hi_a)) in enumerate(zones):
        area = rng.uniform(lo_a, hi_a)
        h = rng.uniform(2.7, 3.2)
        heights.append(h)
        n_win = {"living": rng.integers(1, 3), "bedroom": 1, "kitchen": rng.integers(0, 2), "corridor": 0,
                 "bathroom": rng.integers(0, 2)}[t]
        wins = [
            (rng.uniform(0.3, 0.6) if t == "bathroom" else rng.uniform(0.8, 3.0), int(rng.integers(4)))
            for _ in range(n_win)
        ]
        _thermal_zone(rng, a, z, area, h, wins)
    density = ["sparse", "normal", "rich"][rng.choice(3, p=[0.2, 0.6, 0.2])]
    device_ids: list[list[str]] = []
    for z, t in enumerate(types):
        slots: list[tuple[int, dict]] = []
        n_lamps = {"living": rng.integers(2, 4), "bedroom": rng.integers(1, 3)}.get(t, 1)
        for _ in range(n_lamps):
            slots.append((DC["lamp"], {"lm": rng.uniform(600, 1500)}))
        if a["win_area"][z].sum() > 0.7 and rng.random() < rng.uniform(0.3, 1.0):
            slots.append((DC["curtain"], {}))
        p_ac = {"bedroom": 0.9, "living": 0.6, "kitchen": 0.05}.get(t, 0.0)
        has_ac = rng.random() < p_ac
        if has_ac:
            area = a["area_m2"][z]
            pk = rng.choice([0.5, 0.75]) if area <= 10 else (1.0 if area <= 16 else 1.5)
            slots.append((DC["ac"], {"cap": pk * 2640.0, "cop": rng.uniform(2.8, 3.6),
                                     "inv": rng.random() < 0.4, "metered": rng.random() < 0.5}))
        if t in ("living", "bedroom") and rng.random() < (0.3 if has_ac else 0.7):
            slots.append((DC["fan"], {"w": rng.uniform(35, 60)}))
        if t == "living" and rng.random() < 0.5:
            slots.append((DC["plug"], {"kind": APPLIANCES.index("tv")}))
        if t == "kitchen" and rng.random() < 0.5:
            slots.append((DC["plug"], {"kind": APPLIANCES.index("rice_cooker")}))
        ids = []
        for d, (cls, kw) in enumerate(slots[:MAX_DEV_PER_ZONE]):
            a["dev_class"][z, d] = cls
            a["lamp_lm"][z, d] = kw.get("lm", 0.0)
            a["ac_cap_w"][z, d] = kw.get("cap", 0.0)
            a["ac_cop"][z, d] = kw.get("cop", 3.0)
            a["ac_inverter"][z, d] = kw.get("inv", False)
            a["ac_metered"][z, d] = kw.get("metered", False)
            a["fan_w"][z, d] = kw.get("w", 0.0)
            a["plug_kind"][z, d] = kw.get("kind", -1)
            ids.append(f"Z{z + 1}_{cls}_{d}")
        device_ids.append(ids)
        a["lamp_uf"][z] = rng.uniform(0.4, 0.6) * rng.uniform(2.0, 3.0)
        main = t in ("living", "bedroom")
        if density == "rich":
            a["has_pir"][z] = a["has_mmwave"][z] = a["has_temp"][z] = a["has_lux"][z] = True
        elif density == "normal":
            a["has_pir"][z] = t != "bathroom"
            a["has_mmwave"][z] = main
            a["has_temp"][z] = a["has_lux"][z] = t in ("living", "bedroom", "kitchen")
        else:
            a["has_pir"][z] = main
            a["has_temp"][z] = a["has_lux"][z] = t == "living"
    # occupants
    max_occ = 2 if tmpl == "apt_studio" else MAX_OCC
    n_occ = int(rng.integers(1, max_occ + 1))
    personas = []
    for _ in range(n_occ):
        personas.append(PERSONAS[rng.choice(len(PERSONAS), p=PERSONA_WEIGHTS)])
    if "family_kid" in personas:
        n_occ = max(n_occ, 3) if max_occ >= 3 else n_occ
        personas = ["family_kid"] * n_occ
    for o, persona in enumerate(personas):
        _occupant_prefs(rng, a, o, persona)
    _assign_activity_zones(a, types, personas, rng)
    edges = _adjacency(types)
    zone_ids = [f"Z{i + 1}" for i in range(len(types))]
    _finish(a, types, edges, rng, zone_ids, heights=heights)
    tariff_kind = tariff or ("tou" if rng.random() < 0.5 else "flat")
    p_cap = 3150.0 if tmpl == "tipe70" else 1980.0
    s, label = _scalars(rng, split, days, tariff_kind, p_cap)
    s["corridor_idx"] = np.int32(types.index("corridor") if "corridor" in types else -1)
    params = EnvParams(**a, **s)
    meta = HouseMeta(f"{split}-{idx}", split, seed, tmpl, zone_ids, types, edges, device_ids, personas, label,
                     density, {"tariff": tariff_kind})
    return params, meta


def real_home(days: int = 7, seed: int = 0, split: str = "test_iid", personas: list[str] | None = None,
              tariff: str | None = None) -> tuple[EnvParams, HouseMeta]:
    """`real_home_v1` preset from configs/home/real_home_v1/{home,devices}.yaml."""
    base = ROOT / "configs" / "home" / "real_home_v1"
    home = yaml.safe_load((base / "home.yaml").read_text(encoding="utf-8"))
    specs = load_devices(base / "devices.yaml")
    rng = np.random.default_rng(seed + 777)
    zones = home["zones"]
    zid = [z["id"] for z in zones]
    types = [z["type"] for z in zones]
    a = _empty()
    heights = []
    for i, z in enumerate(zones):
        wins = [(w["area_m2"], ORIENT[w["orient"]]) for w in z.get("windows", [])]
        heights.append(z["height_m"])
        _thermal_zone(rng, a, i, z["area_m2"], z["height_m"], wins)
        sen = z.get("sensors", {})
        a["has_pir"][i] = sen.get("pir", False)
        a["has_mmwave"][i] = sen.get("mmwave", False)
        a["has_temp"][i] = sen.get("temp", False)
        a["has_lux"][i] = sen.get("lux", False)
        a["lamp_uf"][i] = 0.5 * 2.5
    device_ids: list[list[str]] = [[] for _ in zones]
    monitored = {s.physics.get("monitors") for s in specs if s.physics.get("monitors")}
    for s in specs:
        z = zid.index(s.zone)
        if s.physics.get("appliance") == "ac_monitor":
            continue  # power monitor folded into the AC slot (ac_metered)
        d = len(device_ids[z])
        a["dev_class"][z, d] = s.class_index
        if s.cls == "lamp":
            a["lamp_lm"][z, d] = s.physics.get("lumen_max", 800)
        elif s.cls == "ac":
            a["ac_cap_w"][z, d] = 1000.0 * s.physics.get("cooling_kw_nominal", 2.6)
            a["ac_cop"][z, d] = s.physics.get("cop_nominal", 3.2)
            a["ac_inverter"][z, d] = bool(s.physics.get("inverter", False))
            a["ac_metered"][z, d] = s.id in monitored
        elif s.cls == "fan":
            a["fan_w"][z, d] = s.physics.get("power_w", 45)
        elif s.cls == "plug":
            a["plug_kind"][z, d] = APPLIANCES.index(s.physics.get("appliance", "tv"))
        device_ids[z].append(s.id)
    personas = personas or [o["persona"] for o in home["occupants"]]
    for o, persona in enumerate(personas):
        _occupant_prefs(rng, a, o, persona)
    _assign_activity_zones(a, types, personas, rng)
    edges = [(zid.index(i), zid.index(j)) for i, j in home["adjacency"]]
    _finish(a, types, edges, rng, zid, heights=heights)
    s, label = _scalars(rng, split, days, tariff or home.get("tariff", "flat"), float(home["p_cap_w"]))
    s["corridor_idx"] = np.int32(types.index("corridor"))
    params = EnvParams(**a, **s)
    meta = HouseMeta("real_home_v1", split, seed, "real_home_v1", zid, types, edges, device_ids, personas,
                     label, "custom", {"zone_names": [z["name"] for z in zones]})
    return params, meta


def stack(params_list: list[EnvParams]) -> EnvParams:
    return EnvParams(*[np.stack([np.asarray(getattr(p, f)) for p in params_list]) for f in EnvParams._fields])


def batch(split: str, n: int, days: int = 7, start: int = 0, **kw: Any) -> tuple[EnvParams, list[HouseMeta]]:
    out = [generate(split, start + i, days, **kw) for i in range(n)]
    return stack([p for p, _ in out]), [m for _, m in out]


def replace(p: EnvParams, **kw: Any) -> EnvParams:
    """Override scalar knobs on (possibly batched) params, broadcasting to the batch."""
    fields = {}
    for k, v in kw.items():
        cur = np.asarray(getattr(p, k))
        fields[k] = np.broadcast_to(np.asarray(v, dtype=cur.dtype), cur.shape).copy()
    return p._replace(**fields)
