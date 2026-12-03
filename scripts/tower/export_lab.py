"""Export everything the TowerSwarm Lab shows → lab/data/{lab,episodes}.json (docs/23).

    python scripts/tower/export_lab.py [--ckpt reports/raw/tower/train/mfmappo_s0/best.npz]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from homeswarm.tower import building_gen as bg
from homeswarm.tower import comfort, policies, runner
from homeswarm.tower import spec as S
from homeswarm.tower.env import TowerEnv

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "reports" / "raw" / "tower"
OUT = ROOT / "lab" / "data"
U = S.MAX_UNITS
SHORT = {"corridor": "Koridor", "lift_lobby": "Lift", "lobby": "Lobi", "gym": "Gym", "hall": "Aula", "cowork": "Co-work",
         "kids": "Kids", "musholla": "Musholla", "office": "Kantor", "basement": "Parkir"}
WIDTH = {"unit": 1.0, "corridor": 1.6, "lift_lobby": 0.8, "lobby": 3.5, "office": 1.0, "hall": 2.5, "gym": 1.5,
         "cowork": 1.8, "kids": 0.8, "musholla": 0.8, "basement": 3.0}
CATALOG = [
    ("Basement", "Luminer dengan sensor HF/radar", "presence + standby 10% (jalur evakuasi)", "DALI/relay", False),
    ("Basement", "Detektor CO parkir", "CO ppm → shield ventilasi", "4–20 mA / Modbus", False),
    ("Basement", "VFD HVAC (kelas ABB ACH580) + jet/exhaust fan", "level ventilasi", "Modbus/BACnet", False),
    ("Basement", "Charger EV AC 7,4 kW ber-OCPP (kelas ABB Terra AC, Wallbox)", "level charging (agen plant)", "OCPP 1.6J/2.0.1", False),
    ("Basement", "Grundfos Hydro MPC", "pompa transfer 0/1/2", "Modbus / BACnet via CIM/CIU", False),
    ("Basement", "Milesight EM400-UDL", "level tangki bawah/atas", "LoRaWAN / NB-IoT", False),
    ("Lobi", "Milesight VS133 (ToF + AI)", "people counter pintu", "LoRaWAN / PoE", False),
    ("Lobi", "Milesight AM319 (9-in-1 IAQ)", "CO₂/suhu/RH/lux/PIR", "LoRaWAN", False),
    ("Lobi", "VRF + gateway BACnet", "AC off/23–28 °C", "BACnet/IP", False),
    ("Lobi", "Driver LED DALI-2 + sensor cahaya", "dimming + daylight harvesting", "DALI-2", False),
    ("Lobi", "Smart parcel locker (kelas PopBox)", "kurangi kurir menunggu", "API", False),
    ("Lobi", "Terminal kepuasan 1-tombol (kelas HappyOrNot)", "label kepuasan nyata", "Wi-Fi", False),
    ("Lift", "KONE DX + Elevator Call / Equipment Status API", "kabin aktif 2/3/4, data antrean", "KONE API", False),
    ("Lift", "Otis CompassPlus", "destination dispatch (alternatif)", "integrasi akses", False),
    ("Lift lobby", "Aqara Presence Sensor FP2 (mmWave)", "presence multi-orang", "Wi-Fi", False),
    ("Koridor", "Modul mmWave 24 GHz (LD2410/LD2450, Tuya)", "presence murah (orang diam terdeteksi)", "UART/Zigbee", False),
    ("Koridor", "Sensor PIR lama", "presence legacy (meleset untuk orang diam)", "—", False),
    ("Koridor", "Sensibo Air Pro / IR blaster", "AC split via IR + CO₂/TVOC", "Wi-Fi REST", False),
    ("Amenitas", "Butlr Heatic 2/2+", "okupansi thermal anonim", "wireless/wired", False),
    ("Amenitas", "Damper fresh-air bermotor (kelas Belimo)", "ventilasi DCV", "BACnet/analog", False),
    ("Amenitas", "Kalender booking aula (aplikasi pengelola)", "pre-cooling acara", "API", False),
    ("Kolam", "Pompa filtrasi + VFD, sensor kimia (kelas Blue Connect)", "jadwal 8 jam/hari (agen plant)", "Wi-Fi/Modbus", False),
    ("Unit (opt-in)", "Smart AC controller + presence (Sensibo, FP2, smart lock)", "6 mode fleksibilitas, override penghuni", "Wi-Fi/Zigbee", False),
    ("Atap", "Inverter PV (kelas Huawei SUN2000/SMA) + BESS C&I", "PV tanpa ekspor, BESS 5 level", "Modbus TCP", False),
    ("Atap", "Stasiun cuaca", "forecast PV & beban", "RS485", False),
    ("Panel", "Meter panel (kelas Schneider PowerTag, Shelly Pro 3EM)", "sub-metering → label FDD", "Modbus/Wi-Fi", False),
    ("Semua lantai", "SwarmNode-C (ESP32-S3 + mmWave 60 GHz + thermopile 8×8 + CO₂ + lux)", "presence/count + FDD TinyML + simpul peta", "Thread/BLE/PoE", True),
    ("Koridor/unit", "IR-CT AC Node (IR + CT clamp + probe supply-air)", "AC closed-loop, COP, deteksi filter/refrigeran", "Wi-Fi/Thread", True),
    ("Koridor/lift", "Comfort Button (BLE 3 pilihan)", "label kenyamanan bertempat → personalisasi ComfortNet", "BLE", True),
    ("Lift lobby", "Lift-Lobby Crowd Beacon (thermopile)", "antrean per lantai → dispatch & parkir lift", "Thread", True),
    ("Chute sampah", "Smart Chute Sensor (level + VOC/H₂S + suhu)", "jadwal angkut, deteksi panas", "LoRaWAN", True),
    ("Ruang pompa", "Pump Health Kit (akselerometer + arus)", "prediksi kerusakan pompa", "LoRaWAN", True),
    ("Core", "Grid-aware Gateway", "sinyal DR utilitas → gedung sebagai VPP", "OpenADR (usulan)", True),
]


def layout(p):
    zones, idx = [], {}
    for z in range(S.MAX_Z - 1):
        if not bool(p.zmask[z]):
            continue
        zt = S.ZONE_TYPES[int(p.ztype[z])]
        fl = int(p.floor[z])
        if zt == "unit":
            upf = int(sum(1 for k in range(U) if bool(p.zmask[k]) and int(p.floor[k]) == fl))
            pos = int(z % upf)
            col = pos if pos < upf // 2 else pos + 2
            short = f"{fl}-{pos + 1:02d}"
        else:
            col = {"corridor": 5, "lift_lobby": 6}.get(zt, z - U)
            short = SHORT[zt]
        idx[z] = len(zones)
        zones.append({"i": len(zones), "z": z, "type": zt, "floor": fl, "col": col, "w": WIDTH[zt], "short": short})
    return zones, idx


def learned_for_episodes(ckpt: str | None, summ: dict | None) -> dict[str, str]:
    """Up to two learned variants for the building panels: the best by ET2 and Hive-dec (the swarm)."""
    if ckpt:
        return {policies.variant_seed(Path(ckpt).parent.name)[0]: ckpt}
    best = policies.best_per_variant(ROOT)
    if not best:
        return {}
    order = sorted(best)
    if summ and summ.get("variants"):
        order = sorted(best, key=lambda v: summ["variants"].get(v, {}).get("monetised_rel_iqm_ci", [9])[0])
    pick = order[:1] + [v for v in ("hive_dec",) if v in best and v not in order[:1]]
    return {v: best[v] for v in pick}


def episodes(learned: dict[str, str]):
    env = TowerEnv()
    p = bg.reference(split="test_iid", days=1, seed=3)
    zones, idx = layout(p)
    keep = np.array([zz["z"] for zz in zones])
    pols = {"bms_schedule": runner.rbc_policy("bms_schedule"), "smart_rbc": runner.rbc_policy("smart_rbc")}
    for v, ck in learned.items():
        pols[v] = policies.load(f"ckpt:{ROOT / ck}")[1]
    pb = jax.tree_util.tree_map(lambda x: jnp.asarray(x)[None], p)
    out = {"steps": S.STEPS_PER_DAY, "frames": 96, "contract_kw": float(p.contract_kw), "policies": {}, "kpi": {}}
    for name, pol in pols.items():
        fn = runner.make_rollout(pol, env, S.STEPS_PER_DAY, trace=True)
        tr = jax.device_get(fn(pb, jax.random.split(jax.random.PRNGKey(5), 1)))
        tr = {k: np.asarray(v)[0] for k, v in tr.items()}
        r1 = lambda a, d=1: np.round(a.astype(float), d).tolist()  # noqa: E731
        series = {"p_grid": r1(tr["p_grid"]), "pv": r1(tr["pv_kw"]), "price": r1(tr["price"], 0), "t_out": r1(tr["t_out"]),
                  "soc": r1(100 * tr["soc"] / max(float(p.bess_kwh), 1.0)), "tank": r1(100 * tr["tank"] / float(p.tank_m3)),
                  "cost_cum": r1(np.cumsum(tr["cost"]), 0), "dissat_cum": r1(np.cumsum(tr["dissat_ph"])), "wait_s": r1(tr["wait_s"])}
        fr = slice(1, None, 3)
        zl = {"t_air": r1(tr["z_t_air"][fr][:, keep]), "pd": r1(tr["z_pd"][fr][:, keep], 2),
              "people": r1(tr["z_people"][fr][:, keep]), "light": tr["z_light"][fr][:, keep].astype(int).tolist(),
              "ac_on": tr["z_ac_on"][fr][:, keep].astype(int).tolist(), "co2": r1(tr["z_co2"][fr][:, keep], 0)}
        out["policies"][name] = {"series": series, "z": zl}
        out["kpi"][name] = {k: float(v[0]) for k, v in runner.kpis({k: v[None] for k, v in tr.items()}, S.STEPS_PER_DAY).items()}
        print("episode", name, round(out["kpi"][name]["Cost_day"]), flush=True)
    return out, zones


def learning():
    res = {}
    for log in sorted((RAW / "train").glob("*_s*/log.jsonl")):
        if "smoke" in log.parent.name:
            continue
        rows = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{"update')]
        ev = [r for r in rows if "val_return_day" in r]
        if not ev:
            continue
        sub = rows[:: max(1, len(rows) // 150)]
        res[log.parent.name] = {
            "steps": [r["agent_steps"] / 1e6 for r in ev], "val_return": [r["val_return_day"] for r in ev],
            "val_cost": [r["val_cost_day"] for r in ev], "val_dissat": [r["val_dissat_ph_day"] for r in ev],
            "ref_return": ev[0]["val_ref_return_day"], "ref_cost": ev[0]["val_ref_cost_day"],
            "train_steps": [r["agent_steps"] / 1e6 for r in sub], "train_reward": [r["reward_mean"] for r in sub]}
    return res


def comfort_curves():
    cp = comfort.load()
    ta = np.arange(18.0, 35.01, 0.25)
    curves = {}
    for lab, ac, met in (("ber-AC, duduk (met 1,1)", 1.0, 1.1), ("ventilasi alami, duduk", 0.0, 1.1),
                         ("ber-AC, berjalan di lobi (met 1,4)", 1.0, 1.4), ("ber-AC, gym (met 3,2)", 1.0, 3.2)):
        curves[lab] = np.round(np.asarray(comfort.p_dissat(cp, jnp.asarray(ta), 60.0, 0.1, met, 0.5, 28.0, ac)), 3).tolist()
    et1 = json.loads((RAW / "et1_comfort.json").read_text()) if (RAW / "et1_comfort.json").exists() else None
    return {"ta": ta.tolist(), "curves": curves, "et1": et1}


def fdd_tickets():
    f = ROOT / "data" / "processed" / "fdd_test_probs.npz"
    if not f.exists():
        return []
    z = np.load(f)
    probs, Y, tau, k = z["probs"].astype(np.float32), z["Y"], float(z["tau"]), int(z["k"])
    b = 0
    p = bg.batch("test_iid", 1, days=4, start=0, fault_rate=0.12)
    pub = list(range(U, S.MAX_Z - 1))
    alarm = (1.0 - np.nan_to_num(probs[b, ..., 0], nan=1.0)) > tau
    tickets = []
    for j, zz in enumerate(pub):
        if not bool(p.zmask[0, zz]):
            continue
        run = 0
        for t in range(alarm.shape[0]):
            run = run + 1 if alarm[t, j] else 0
            if run == k:
                pr = np.nan_to_num(probs[b, t, j])
                pred = int(pr[1:].argmax() + 1)
                truth = int(Y[b, t:, j].max()) if Y[b, t:, j].max() > 0 else 0
                zt = S.ZONE_TYPES[int(p.ztype[0, zz])]
                fl = int(p.floor[0, zz])
                tickets.append({"t": t, "when": f"H{t // 288 + 1} {(t % 288) * 5 // 60:02d}:{(t % 288) * 5 % 60:02d}",
                                "zone": f"{SHORT[zt]} {'L' + str(fl) if fl > 0 else ('GF' if fl == 0 else 'B' + str(-fl))}",
                                "pred": S.FAULTS[pred], "truth": "alarm palsu" if truth == 0 else S.FAULTS[truth],
                                "correct": truth == pred, "conf": float(1 - pr[0])})
    return sorted(tickets, key=lambda x: x["t"])


def crowdcast_example():
    f = ROOT / "data" / "processed" / "crowdcast_fedavg.pt"
    if not f.exists() or not (ROOT / "data" / "processed" / "tower_telemetry_test_iid.npz").exists():
        return None
    try:
        import torch
    except ImportError:  # lab container without PyTorch
        return None

    spec_ = importlib.util.spec_from_file_location("cc", ROOT / "scripts" / "tower" / "train_crowdcast.py")
    cc = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(cc)
    te = cc.features("test_iid")
    pe, truth, tod, dow, ev, zt, hall, zmask = te
    b = int(np.argmax([(np.asarray(z) > 0).any() for z in ev[..., 0]]))  # a building with a hall event
    hz = int(np.argmax(hall[b]))
    zm = np.zeros_like(zmask[b: b + 1])
    zm[0, hz] = True
    X, Y = cc.samples(pe[b: b + 1], truth[b: b + 1], tod, dow[b: b + 1], ev[b: b + 1], zt[b: b + 1], hall[b: b + 1], zm, (0, 10**6))
    net = cc.Net(X.shape[1])
    net.load_state_dict(torch.load(f))
    with torch.no_grad():
        pred = np.expm1(net(torch.tensor(X)).numpy()[:, 0]).clip(0)
    ts = np.arange(cc.HIST, cc.HIST + len(pred)) + 6
    hb = np.array([np.expm1(pe[b, [t for t in range(2 * S.STEPS_PER_DAY) if (t * 5 // 60) % 24 == h], hz]).mean() for h in range(24)])
    return {"t": (ts * 5 / 60).round(2).tolist(), "actual": Y[:, 0].round(1).tolist(), "pred": pred.round(1).tolist(),
            "habit": hb[(ts * 5 // 60) % 24].round(1).tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="force one checkpoint for the building panels")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    summ = None
    for eid in ("et2", "et0"):
        f = RAW / eid / "summary.json"
        if f.exists():
            summ = json.loads(f.read_text())
            break
    ep, zones = episodes(learned_for_episodes(args.ckpt, summ))
    kpi = {}
    if summ and summ.get("variants"):
        for v, x in summ["variants"].items():
            if v != "noop" and not v.endswith("_consensus"):
                kpi[v] = {**x["kpi_mean"], "_seeds": x["n_seeds"], "_rel": x["monetised_rel_iqm_ci"]}
        base_order = {"bms_schedule": 0, "smart_rbc": 1}
        kpi = dict(sorted(kpi.items(), key=lambda kv: (base_order.get(kv[0], 2), kv[1]["_rel"][0])))
    if not kpi:  # no ET2 summary yet → reference-building episode KPIs (+ monetised parts)
        spec_ = importlib.util.spec_from_file_location("rev", ROOT / "scripts" / "tower" / "run_eval.py")
        rev = importlib.util.module_from_spec(spec_)
        spec_.loader.exec_module(rev)
        kpi = {n: {**k, **{f"M_{m}": float(v) for m, v in rev.monetised({kk: np.asarray(vv) for kk, vv in k.items()}).items()}}
               for n, k in ep["kpi"].items()}
    ci_note = ""
    if summ:
        src = summ.get("variants") or summ["policies"]
        ci_note = " · ".join(f"{n}: total vs smart-RBC IQM {v['monetised_rel_iqm_ci'][0]:.3f} "
                             f"[{v['monetised_rel_iqm_ci'][1]:.3f}, {v['monetised_rel_iqm_ci'][2]:.3f}]"
                             + (f" ({v['n_seeds']} seed)" if "n_seeds" in v else "") for n, v in src.items() if n != "noop")
    lab = {
        "meta": {"generated": time.strftime("%Y-%m-%d"), "building": "Menara Swarm (referensi)",
                 "eval_note": (f"KPI = rata-rata {summ['buildings']} gedung uji yang tidak pernah dilihat × {summ['days']} hari (split {summ['split']}). "
                               "BMS-Schedule = cara gedung dijalankan hari ini; Smart-RBC = aturan ahli yang kuat; varian learner digabung atas semua seed (lihat tab Eksperimen untuk melatih lebih banyak).") if summ
                 else "KPI = satu hari gedung referensi Menara Swarm (evaluasi multi-gedung belum dijalankan).",
                 "ci_note": ci_note,
                 "learning_note": "Setiap titik = policy greedy dievaluasi di 8 gedung validasi (belum pernah dilatih) × 2 hari, dibandingkan Smart-RBC di gedung & seed yang sama. "
                                  "Return = −(tagihan listrik + harga ketidaknyamanan/IAQ/cahaya/override/lift/EV/...)/1000 dari agen yang bisa dikendalikan. "
                                  "MF-MAPPO = critic mean-field; IPPO = critic lokal; Hive = spesies perangkat + pesan area; Hive terdesentralisasi = tiap node edge belajar sendiri + gossip (swarm learning)."},
        "layout": zones, "kpi": kpi, "learning": learning(), "comfort": comfort_curves(),
        "fdd": {"et3": json.loads((RAW / "et3_fdd.json").read_text()) if (RAW / "et3_fdd.json").exists() else None,
                "et4": json.loads((RAW / "et4_ops_value.json").read_text()) if (RAW / "et4_ops_value.json").exists() else None,
                "tickets": fdd_tickets()},
        "crowdcast": {"et5": json.loads((RAW / "et5_crowdcast.json").read_text()) if (RAW / "et5_crowdcast.json").exists() else None,
                      "example": crowdcast_example()},
        "robust": json.loads((RAW / "et6_et7.json").read_text()) if (RAW / "et6_et7.json").exists() else None,
        "catalog": [{"loc": a, "device": b, "role": c, "proto": d, "proposed": e} for a, b, c, d, e in CATALOG],
    }
    # fdd_test_probs.npz / tower_telemetry_test_iid.npz are large and not in git: keep the last export's panels
    # (a fresh clone has them in lab.json) instead of blanking them
    prev = json.loads((OUT / "lab.json").read_text(encoding="utf-8")) if (OUT / "lab.json").exists() else {}
    if not lab["fdd"]["tickets"]:
        lab["fdd"]["tickets"] = prev.get("fdd", {}).get("tickets", [])
    if lab["crowdcast"]["example"] is None:
        lab["crowdcast"]["example"] = prev.get("crowdcast", {}).get("example")
    (OUT / "lab.json").write_text(json.dumps(lab, ensure_ascii=False))
    (OUT / "episodes.json").write_text(json.dumps(ep))
    print("wrote", OUT, {f.name: f.stat().st_size // 1024 for f in OUT.glob("*.json")}, "KB")


if __name__ == "__main__":
    main()
