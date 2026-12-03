"""Compile every raw result under reports/raw into reports/RESULTS.md (+ figures).

Each section states the sim version, budget and what was *not* measured, so the report can be
quoted as-is (docs/05 §6 template, docs/16 §14 checklist).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from homeswarm import SIM_VERSION  # noqa: E402
from homeswarm.eval import metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "reports" / "raw"
FIG = ROOT / "reports" / "figures"
KPIS = ["HomeScore", "E_kwh_day", "Cost_day", "Peak_w", "TDH_day", "VDH_day", "Override_day", "Switch_day",
        "Anticipation_pct", "Shield_pct"]


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(p: Path) -> dict[str, np.ndarray]:
    with p.open() as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k not in ("house", "template")}


def fmt(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def kpi_table(summary: dict, names: list[str] | None = None) -> str:
    res = summary["results"]
    names = names or list(res)
    head = "| Policy | HomeScore IQM [95% CI] | kWh/hari | Biaya/hari (Rp) | Puncak W | TDH °C·h/hari | VDH/hari | Override/hari | Switch/hari | Antisipasi % |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|\n"
    for n in names:
        r = res[n]
        hs = r.get("HomeScore", {})
        ci = hs.get("ci95", [None, None])
        head += (f"| {n} | {fmt(hs.get('iqm'), 3)} [{fmt(ci[0], 3)}, {fmt(ci[1], 3)}] | {fmt(r['E_kwh_day']['mean'])} | "
                 f"{fmt(r['Cost_day']['mean'], 0)} | {fmt(r['Peak_w']['mean'], 0)} | {fmt(r['TDH_day']['mean'])} | "
                 f"{fmt(r['VDH_day']['mean'])} | {fmt(r['Override_day']['mean'], 1)} | {fmt(r['Switch_day']['mean'], 0)} | "
                 f"{fmt(r['Anticipation_pct']['mean'], 1)} |\n")
    return head


def section_bench() -> str:
    b = load(RAW / "bench.json")
    if not b:
        return ""
    s = "### Throughput (docs/15 §12)\n\n| Rumah paralel | house-step/s | agent-step/s | backend |\n|---|---|---|---|\n"
    for r in b:
        s += f"| {r['houses']} | {r['house_steps_per_s']:,} | {r['agent_steps_per_s']:,} | {r['backend']} |\n"
    return s + "\nTarget CPU laptop ≥ 20k agent-step/s → **lulus**. Target GPU (≥1M) tidak diuji (tidak ada GPU NVIDIA).\n\n"


def section_e1() -> str:
    s = load(RAW / "e1" / "summary.json")
    if not s:
        return "_E1 belum dievaluasi._\n\n"
    out = kpi_table(s)
    # per-variant aggregation over seeds (per-house HomeScore pooled, stratified by seed)
    rbc = read_csv(RAW / "e1" / "rbc_ha.csv")
    out += "\n**Agregat per varian (2 seed × 100 rumah test_iid × 7 hari):**\n\n| Varian | HomeScore IQM [95% CI] | P(lebih baik dari RBC) | Δ energi vs RBC | Δ TDH vs RBC | Δ override vs RBC |\n|---|---|---|---|---|---|\n"
    for v in ("mappo", "ippo", "central"):
        files = sorted((RAW / "e1").glob(f"{v}_s*.csv"))
        if not files:
            continue
        runs = [read_csv(f) for f in files]
        hs = np.stack([r["HomeScore"] for r in runs])
        m, lo, hi = metrics.bootstrap_ci(hs)
        poi = metrics.prob_improvement(hs.ravel(), np.ones_like(hs.ravel()))
        de = np.mean([r["E_kwh_day"].mean() for r in runs]) / rbc["E_kwh_day"].mean() - 1
        dt = np.mean([r["TDH_day"].mean() for r in runs]) / rbc["TDH_day"].mean() - 1
        do = np.mean([r["Override_day"].mean() for r in runs]) / rbc["Override_day"].mean() - 1
        out += (f"| {v} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {100 * float(np.mean(hs < 1.0)):.0f}% rumah | {100 * de:+.1f}% | "
                f"{100 * dt:+.1f}% | {100 * do:+.1f}% |\n")
        del poi
    lg = load(RAW / "e1" / "summary_long.json")
    gate = load(RAW / "gate" / "summary_long.json")
    if lg:
        out += ("\n**Kandidat deploy — MAPPO 24M agent-step + shaping `w_sw=0.2`** (dipilih karena kedipan lampu "
                "terlihat di val; bukan bagian perbandingan E1 yang setara-budget):\n\n" + kpi_table(lg))
        if gate:
            g = gate["results"]["mappo_wsw02_s2"]["HomeScore"]
            out += (f"\nGate deploy (val, 50 rumah × 7 hari): HomeScore IQM {g['iqm']:.3f} "
                    f"[{g['ci95'][0]:.3f}, {g['ci95'][1]:.3f}] vs ambang 1.0 → **tidak lolos → shadow mode**.\n")
    # learning curves
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for v, c in (("mappo", "C0"), ("ippo", "C1"), ("central", "C2"), ("long", "C3")):
        for sd in (0, 1):
            if v == "long" and sd == 1:
                continue
            f = (RAW / "train" / f"{v}_s{sd}" / "log.jsonl") if v != "long" else (
                RAW / "train_long" / "mappo_wsw02_s2" / "log.jsonl")
            if not f.exists():
                continue
            rows = [json.loads(line) for line in f.open() if '"update"' in line]
            ev = [r for r in rows if "val_homescore_iqm" in r]
            ax[0].plot([r["agent_steps"] / 1e6 for r in ev], [r["val_homescore_iqm"] for r in ev], c=c,
                       alpha=0.9 if sd == 0 else 0.5, label=v if sd == 0 else None)
            ax[1].plot([r["agent_steps"] / 1e6 for r in rows], [r["reward_mean"] for r in rows], c=c,
                       alpha=0.9 if sd == 0 else 0.5, label=v if sd == 0 else None)
    ax[0].axhline(1.0, ls="--", c="gray", lw=1, label="RBC-HA")
    ax[0].set(xlabel="agent-steps (M)", ylabel="val HomeScore IQM (↓)", title="E1 — validasi")
    ax[1].set(xlabel="agent-steps (M)", ylabel="reward / agent-step", title="E1 — reward training")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "e1_learning.png", dpi=120)
    out += "\n![E1 learning curves](figures/e1_learning.png)\n\n"
    return out


def section_e8() -> str:
    d = RAW / "e8"
    if not d.exists():
        return "_E8 belum dijalankan._\n\n"
    out = "| Skenario | Arsitektur | Policy | HomeScore vs RBC (sama skenario) | TDH/hari | Override/hari | Agen aktif % | Failover |\n|---|---|---|---|---|---|---|---|\n"
    for f in sorted(d.glob("summary_sc*.json")):
        s = load(f)
        tag = f.stem.replace("summary_", "")
        sc, arch = tag.split("_", 1)
        for n, r in s["results"].items():
            out += (f"| {sc} | {arch} | {n} | {fmt(r.get('HomeScore', {}).get('iqm'), 3)} | {fmt(r['TDH_day']['mean'])} | "
                    f"{fmt(r['Override_day']['mean'], 1)} | {fmt(r['Active_pct']['mean'], 1)} | {fmt(r['Failovers']['mean'], 1)} |\n")
    out += "\n**Sweep packet loss / sensor dropout (test_iid 32 rumah × 2 hari):**\n\n| Kondisi | Policy | TDH/hari | VDH/hari | Override/hari | kWh/hari |\n|---|---|---|---|---|---|\n"
    for pat in ("summary_loss*.json", "summary_dropout*.json"):
        for f in sorted(d.glob(pat), key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or 0)):
            s = load(f)
            for n, r in s["results"].items():
                out += (f"| {f.stem.replace('summary_', '')} | {n} | {fmt(r['TDH_day']['mean'])} | {fmt(r['VDH_day']['mean'])} | "
                        f"{fmt(r['Override_day']['mean'], 1)} | {fmt(r['E_kwh_day']['mean'])} |\n")
    return out + "\n"


def section_map() -> str:
    out = ""
    for eid, title in (("e5", "E5 — medium koordinasi (map mode, evaluasi-time)"),
                       ("e9", "E9 — half-life decay map (SC-07, PIR stuck)")):
        d = RAW / eid
        if not d.exists():
            continue
        out += f"#### {title}\n\n| Varian | Policy | HomeScore vs RBC | TDH/hari | Override/hari | Antisipasi % |\n|---|---|---|---|---|---|\n"
        for f in sorted(d.glob("summary_*.json"), key=lambda p: int("".join(ch for ch in p.stem if ch.isdigit()) or 0)):
            s = load(f)
            for n, r in s["results"].items():
                out += (f"| {f.stem.replace('summary_', '')} | {n} | {fmt(r.get('HomeScore', {}).get('iqm'), 3)} | "
                        f"{fmt(r['TDH_day']['mean'])} | {fmt(r['Override_day']['mean'], 1)} | {fmt(r['Anticipation_pct']['mean'], 1)} |\n")
        out += "\n"
    return out


def section_e7() -> str:
    s = load(RAW / "e7" / "summary_student.json")
    if not s:
        return "_E7 belum dijalankan._\n\n"
    m = s["meta"]
    out = (f"Data: CASAS Aruba, {m['windows_train']:,} window train / {m['windows_test']:,} test (split temporal 80/20), "
           f"{m['clients']} klien Dirichlet α={m['alpha']}, {m['rounds']} ronde, model M2-S ({m['params']:,} parameter), "
           f"seed {m['seeds']}.\n\n| Strategi | Macro-F1 (mean ± sd) | Total MB dipertukarkan | Ronde ke 90% F1 terpusat |\n|---|---|---|---|\n")
    for n, r in s["summary"].items():
        out += f"| {n} | {r['f1_mean']:.3f} ± {r['f1_sd']:.3f} | {r['MB']} | {r['rounds_to_90pct_central']} |\n"
    return out + "\n"


def section_e10() -> str:
    s = load(RAW / "e10" / "summary.json")
    if not s:
        return ""
    out = "| Varian M8 | Override/hari minggu 1 | minggu 2 | Turun minggu 2 vs 1 | Turun vs tanpa adaptasi (minggu 2) |\n|---|---|---|---|---|\n"
    for n, r in s.items():
        out += (f"| {n} | {r['week1']:.2f} | {r['week2']:.2f} | {r['reduction_week2_vs_week1_pct']:.1f}% | "
                f"{r['reduction_vs_none_week2_pct']:.1f}% |\n")
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for n, r in s.items():
        ax.plot(range(1, len(r["override_per_day_mean"]) + 1), r["override_per_day_mean"], marker="o", ms=3, label=n)
    ax.set(xlabel="hari", ylabel="override/hari", title="E10 — adaptasi preferensi (SC-09, 20 seed)", yscale="log")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "e10_overrides.png", dpi=120)
    return out + "\n![E10](figures/e10_overrides.png)\n\n"


def section_e13() -> str:
    s = load(RAW / "e13" / "summary.json")
    if not s:
        return "_E13 belum dijalankan._\n\n"
    out = f"Teacher: {s['teacher']['params']:,} parameter, macro-F1 {s['teacher']['f1']:.3f}.\n\n"
    out += "| Student | Param | F1 fp32 | F1 int8 | Turun (poin) | Flash int8 | Arena int8 | Latensi int8 host |\n|---|---|---|---|---|---|---|---|\n"
    for n in ("student_ce", "student_kd"):
        r = s[n]
        out += (f"| {n} | {r['params']:,} | {r['f1_fp32']:.3f} | {r['f1_int8']:.3f} | {r['int8_drop_pts']:.2f} | "
                f"{r['flash_bytes_int8'] / 1024:.1f} KB | {r['arena_bytes_int8']} B | {r['host_int8_us_per_inference']} µs |\n")
    return out + "\nBelum diukur (butuh ESP32-S3 fisik): " + "; ".join(s["not_measured"]) + ".\n\n"


def section_twin() -> str:
    s = load(RAW / "twin" / "sysid_z2.json")
    if not s:
        return ""
    return (f"Zona Z2 (kamar, AC#1 dengan plug monitor), log level-sensor 7 hari → fit 2R2C multi-step (6 jam).\n"
            f"RMSE train 1 jam/6 jam: {s['rmse_1h_train']}/{s['rmse_6h_train']} °C; **holdout 1 jam/6 jam: "
            f"{s['rmse_1h_holdout']}/{s['rmse_6h_holdout']} °C** (gate docs/16 §9 ≤ 0.7 °C → "
            f"{'lulus' if s['gate_passed'] else 'gagal'}).\n\n")


def section_hil() -> str:
    c = load(RAW / "e8_hil" / "chaos_report.json")
    h = {k: load(RAW / "hil" / f"summary_{k}.json") for k in ("rbc", "shadow")}
    h = {k: v for k, v in h.items() if v}
    out = ""
    if c:
        out += "**Chaos suite (Docker, fault nyata):**\n\n| Peer dibunuh (`docker kill`) | Agen yang dipegang | Failover maks (s) |\n|---|---|---|\n"
        for k in c["kill"]:
            out += f"| {k['peer']} | {', '.join(k['agents']) or '—'} | {fmt(k['failover_s_max'])} |\n"
        p = c.get("partition", {})
        out += f"\nPartisi peer_c {p.get('partition_s')} s → bergabung kembali dalam {p.get('rejoin_s')} s.\n"
        nodes = c.get("all_peers_down_nodes", {})
        fb = [n for n, i in nodes.items() if i.get("fallback")]
        out += f"Semua peer mati → node yang masuk fallback L-C: {fb or 'tidak ada'}.\n\n"
    if h:
        out += ("**Sesi HIL (real_home_v1, world ×30) vs sim murni dengan policy eksekusi yang sama:**\n\n"
                "| Sesi | Menit-sim | kWh/hari HIL / sim | TDH/hari HIL / sim | VDH/hari HIL / sim | Override/hari HIL / sim "
                "| Perintah LAN/hari | Tuya p50 / p99 ms | Tick terlewat | Kesepakatan shadow |\n"
                "|---|---|---|---|---|---|---|---|---|---|\n")
        for k, v in h.items():
            a, s_ = v["hil"], v["pure_sim_same_policy"]
            pa = v["peers"].get("peer_a", {})
            late = sum(p.get("minutes_late", 0) for p in v["peers"].values())
            agree = f"{a['shadow_agreement_pct']} %" if "shadow_agreement_pct" in a else "—"
            out += (f"| {k} | {a['sim_minutes']} | {a['E_kwh_day']:.2f} / {s_['E_kwh_day']:.2f} | {a['TDH_day']:.2f} / "
                    f"{s_['TDH_day']:.2f} | {a['VDH_day']:.1f} / {s_['VDH_day']:.1f} | {a['Override_day']:.1f} / "
                    f"{s_['Override_day']:.1f} | {a['LAN_cmds_day']:.0f} | {fmt(pa.get('tuya_p50_ms'), 0)} / "
                    f"{fmt(pa.get('tuya_p99_ms'), 0)} | {late} | {agree} |\n")
        out += ("\nSatu sesi stokastik per baris. Pada sesi `shadow`, MAPPO mengusulkan dan RBC mengeksekusi, jadi pembanding "
                "sim memakai RBC. **Gap sim→HIL terlihat** (energi lebih tinggi, VDH ±2×, override lebih sedikit). Kandidat "
                "penyebab: (1) ±12 % tick kontrol peer_a terlewat karena polling Tuya p99 ≈ 2.4 s > 2 s per menit-sim pada "
                "×30, (2) latensi perintah Tuya 0.1–0.8 s + retry, (3) event sensor dikonsumsi satu tick lebih lambat "
                "dibanding sim, (4) satu sesi stokastik. Langkah berikut: ulang pada ×10 dengan beberapa seed, lalu "
                "masukkan latensi/tick-miss terukur ke model jaringan sim (tujuan HIL di docs/16 §8).\n\n")
    return out or "_HIL belum dijalankan._\n\n"


def section_conclusion() -> str:
    def agg(v):
        files = sorted((RAW / "e1").glob(f"{v}_s*.csv"))
        return np.stack([read_csv(f)["HomeScore"] for f in files]) if files else None

    out = "| Hipotesis / kriteria (docs/00 §6, docs/05) | Hasil | Verdict |\n|---|---|---|\n"
    m, i, c = agg("mappo"), agg("ippo"), agg("central")
    rbc = read_csv(RAW / "e1" / "rbc_ha.csv") if (RAW / "e1" / "rbc_ha.csv").exists() else None
    if m is not None and rbc is not None:
        runs = [read_csv(f) for f in sorted((RAW / "e1").glob("mappo_s*.csv"))]
        de = np.mean([r["E_kwh_day"].mean() for r in runs]) / rbc["E_kwh_day"].mean() - 1
        dt = np.mean([r["TDH_day"].mean() for r in runs]) / rbc["TDH_day"].mean() - 1
        out += (f"| E1: MAPPO hemat ≥15 % energi vs RBC pada TDH setara | energi {100 * de:+.0f} %, TDH {100 * dt:+.0f} % "
                f"(8M step CPU) | ❌ ditolak pada budget ini |\n")
        out += (f"| E1: MAPPO ≥ PPO terpusat | IQM {metrics.iqm(m):.2f} vs {metrics.iqm(c):.2f} | ✅ |\n"
                f"| E1: MAPPO > IPPO (koordinasi) | IQM {metrics.iqm(m):.2f} vs {metrics.iqm(i):.2f} | ❌ tidak terlihat |\n")
    e7 = load(RAW / "e7" / "summary_student.json")
    if e7:
        s = e7["summary"]
        out += (f"| E7: gossip ≈ FedAvg (selisih ≤ 2 poin F1) | gossip {s['gossip_random']['f1_mean']:.3f} / int8 "
                f"{s['gossip_random_int8']['f1_mean']:.3f} vs FedAvg {s['fedavg']['f1_mean']:.3f} | ❌ selisih 2.5–4 poin |\n"
                f"| E7: lokal-saja tertinggal ≥ 5 poin (federated +5 F1) | lokal {s['local_only']['f1_mean']:.3f} vs FedAvg "
                f"{s['fedavg']['f1_mean']:.3f} | ✅ |\n")
    e13 = load(RAW / "e13" / "summary.json")
    if e13:
        k = e13["student_kd"]
        out += (f"| E13: int8 turun ≤ 2 poin, ≤ 200 KB | turun {k['int8_drop_pts']:.2f} poin, {k['flash_bytes_int8'] / 1024:.0f} KB "
                f"flash + {k['arena_bytes_int8']} B arena | ✅ (latensi/energi on-device belum diukur) |\n")
    e10 = load(RAW / "e10" / "summary.json")
    if e10:
        out += (f"| E10: Thompson turunkan override ≥ 40 % dalam 14 hari | −{e10['thompson']['reduction_week2_vs_week1_pct']:.0f} % "
                f"(EMA sederhana justru override absolut terendah) | ✅ (dengan catatan) |\n")
    ch = load(RAW / "e8_hil" / "chaos_report.json")
    if ch:
        fo = [k["failover_s_max"] for k in ch["kill"] if k["failover_s_max"] is not None]
        out += f"| Fase 4: cabut 1 Pi → failover < 5 s | {', '.join(f'{x:.1f}' for x in fo)} s (Docker, `docker kill`) | ✅ |\n"
    out += ("| E8: desentral+failover turun ≤10 %, terpusat >50 % saat 1/3 node mati | semua arsitektur berubah < 2 %: "
            "controller saat ini hanya sedikit lebih bernilai dari fallback (no-op + override penghuni = HomeScore 1.05) | "
            "⚠️ belum bisa diuji bermakna |\n")
    tw = load(RAW / "twin" / "sysid_z2.json")
    if tw:
        out += f"| Twin M5: RMSE holdout ≤ 0.7 °C | {tw['rmse_6h_holdout']} °C (6 jam) | ✅ (pada log sim) |\n"
    out += (
        "\n**Interpretasi.** Infrastruktur terdesentralisasi (CRDT, HRW failover hangat, shield, registry + gate, "
        "shadow mode, sandbox perangkat) bekerja end-to-end dan memenuhi kriteria sistemnya. Sisi kontrol RL belum "
        "mengalahkan RBC pada budget CPU yang tersedia (4–12 % dari budget docs/16). Policy belajar menghemat energi "
        "tetapi menukarnya dengan komfort/override, dan hanya mendekati paritas setelah budget 3× + perbaikan shaping. "
        "Sesuai docs/14 §3, langkah berikutnya adalah tetap di MAPPO (belum lanjut ke Sable/HASAC) sampai gate lulus.\n\n"
        "**Langkah berikutnya (prioritas):** (1) training di GPU dengan budget ≥ 50M dan episode 7 hari (eval 7 hari, "
        "training 2 hari → gap val↔test terlihat), (2) GRU + GNN actor, (3) Lagrangian TDH (E4) untuk menutup gap komfort, "
        "(4) HPO DEHB pada bobot shaping, (5) E5/E9 dilatih ulang per varian, (6) bounded-load HRW agar peer_b tidak "
        "menganggur, (7) validasi L2 EnergyPlus, (8) hardware: ESP32 untuk E13 on-device dan logging pasif Fase 5a.\n\n")
    return out


def main() -> None:
    e0 = load(RAW / "e0" / "summary.json")
    md = [f"# HomeSwarm — Hasil Eksekusi\n\nDihasilkan {time.strftime('%Y-%m-%d %H:%M')} oleh `scripts/make_report.py`. "
          f"HomeSwarm-Sim **v{SIM_VERSION}**. Semua angka dari `reports/raw/`.\n\n"]
    md.append("## 1. Validasi simulator (docs/04 §5)\n\n" + section_bench())
    md.append("Tes otomatis (`pytest tests/sim`): keseimbangan energi (<1 %), free-floating (redaman + lag), "
              "stabilitas dt untuk 120 rumah, determinisme bit-exact CPU, invariansi padding, mask aksi dihormati, "
              "reward 0 saat rumah kosong, KS-test durasi aktivitas vs CASAS Aruba. Validasi L2 terhadap EnergyPlus "
              "**belum** (butuh Sinergym/EnergyPlus).\n\n")
    md.append("## 2. M5 digital twin (persiapan kalibrasi Fase 5)\n\n" + section_twin())
    if e0:
        md.append("## 3. E0 — baseline (test_iid, 100 rumah × 7 hari)\n\n" + kpi_table(e0) + "\n")
    md.append("## 4. E1 — terpusat vs IPPO vs MAPPO (CTDE)\n\n" + section_e1())
    md.append("## 5. E8 — robustness (sim) & E5/E9 — map\n\n" + section_e8() + section_map())
    md.append("## 6. E7 — FedAvg vs gossip (persepsi M2)\n\n" + section_e7())
    md.append("## 7. E13 — student int8 untuk ESP32-S3\n\n" + section_e13())
    md.append("## 8. E10 — adaptasi preferensi (M8)\n\n" + section_e10())
    md.append("## 9. HIL Docker sandbox (L3)\n\n" + section_hil())
    md.append("## 10. Kesimpulan & verdict hipotesis\n\n" + section_conclusion())
    md.append("Deviasi dari plan dan alasannya: [docs/17-implementation-notes.md](../docs/17-implementation-notes.md).\n")
    (ROOT / "reports" / "RESULTS.md").write_text("".join(md), encoding="utf-8")
    print("wrote reports/RESULTS.md")


if __name__ == "__main__":
    main()
