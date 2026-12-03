"""Compile TowerSwarm results → reports/TOWER_RESULTS.md (+ figures in reports/figures/tower_*.png)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "reports" / "raw" / "tower"
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "TOWER_RESULTS.md"


def jl(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def rp(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


def ci(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def policy_table(summary: dict) -> list[str]:
    rows = ["| Policy | Total termoneter vs smart-RBC, IQM [95% CI] | P(lebih baik) | Biaya listrik/hari (Rp) | kWh/hari | Puncak kW | Tidak puas jam-orang/hari (%) | IAQ jam-orang | Visual jam-orang | Override/hari | Tunggu lift jam-orang | AC unit kosong kWh | Switch/hari |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in summary["policies"].items():
        k = v["kpi_mean"]
        rows.append(f"| {name} | {ci(v['monetised_rel_iqm_ci'])} | {100 * v['p_better_than_ref_monetised']:.0f}% | "
                    f"{rp(k['Cost_day'])} | {k['kWh_day']:.0f} | {k['Peak_kw']:.0f} | {k['Dissat_ph_day']:.0f} ({k['Dissat_pct']:.1f}%) | "
                    f"{k['IAQ_ph_day']:.0f} | {k['Visual_ph_day']:.1f} | {k['Override_day']:.1f} | {k['Wait_ph_day']:.1f} | "
                    f"{k['E_empty_ac_kwh_day']:.0f} | {k['Switch_day']:.0f} |")
    return rows


def breakdown_table(summary: dict) -> list[str]:
    keys = [("E_ac_kw_un_kwh_day", "AC unit"), ("E_ac_kw_pub_kwh_day", "AC publik"), ("E_light_kwh_day", "Lampu"),
            ("E_fan_kwh_day", "Fan/vent"), ("E_ev_kwh_day", "EV"), ("E_pump_kwh_day", "Pompa"), ("E_elev_kwh_day", "Lift"),
            ("PV_kwh_day", "PV (produksi)"), ("Curtailed_kwh_day", "PV terbuang")]
    rows = ["| Policy | " + " | ".join(n for _, n in keys) + " |", "|---|" + "---|" * len(keys)]
    for name, v in summary["policies"].items():
        k = v["kpi_mean"]
        rows.append(f"| {name} | " + " | ".join(f"{k.get(key, float('nan')):.0f}" for key, _ in keys) + " |")
    rows += ["", "**Komponen biaya termoneter (Rp/hari)**", "",
             "| Policy | Energi | Kenyamanan | IAQ | Visual | Override | Lift | EV | Kolam | Tangki | Puncak | Switch | **Total** |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, v in summary["policies"].items():
        k = v["kpi_mean"]
        parts = ["energy", "comfort", "iaq", "visual", "override", "wait", "ev", "pool", "tank", "peak", "switch", "total"]
        rows.append(f"| {name} | " + " | ".join(rp(k[f"M_{m}"]) for m in parts) + " |")
    return rows


VCOL = {"mfmappo": "#2f6fde", "ippo": "#7d5fd3", "hive": "#18a2a2", "hive_dec": "#1d9a6c", "hive_dec_nomsg": "#b5651d",
        "hive_dec_isolated": "#c2417a"}
LEARNED = ("mfmappo", "ippo", "hive", "hive_dec", "hive_dec_nomsg", "hive_dec_isolated")


def _variant(name: str) -> tuple[str, int]:
    import re

    m = re.match(r"(.+?)_s(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, 0)


def train_logs() -> dict[str, list[dict]]:
    out = {}
    for r in sorted((RAW / "train").glob("*_s*/log.jsonl")):
        if "smoke" in r.parent.name:
            continue
        rows = [json.loads(x) for x in r.read_text().splitlines() if x.startswith('{"update')]
        if rows:
            out[r.parent.name] = rows
    return out


def fig_learning(lines: list[str]) -> None:
    logs = train_logs()
    if not logs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ref = None
    for name, rows in logs.items():
        ev = [x for x in rows if "val_return_day" in x]
        if not ev:
            continue
        v, seed = _variant(name)
        ls = ("-", "--", ":")[seed % 3]
        s_ = np.array([x["agent_steps"] for x in ev]) / 1e6
        lab = v if seed == 0 or not any(_variant(n)[0] == v and _variant(n)[1] < seed for n in logs) else None
        ax[0].plot(s_, [x["val_return_day"] / 1e3 for x in ev], ls=ls, color=VCOL.get(v), label=lab)
        ax[1].plot(s_, [x["val_cost_day"] / 1e6 for x in ev], ls=ls, color=VCOL.get(v), label=lab)
        ref = ev[0]
    if ref:
        ax[0].axhline(ref["val_ref_return_day"] / 1e3, color="k", ls="--", lw=1, label="smart-RBC")
        ax[1].axhline(ref["val_ref_cost_day"] / 1e6, color="k", ls="--", lw=1, label="smart-RBC")
    ax[0].set(xlabel="agent-step (juta)", ylabel="return val / hari (×1000)", title="Return validasi (gedung unseen)")
    ax[1].set(xlabel="agent-step (juta)", ylabel="biaya listrik val (Rp juta/hari)", title="Biaya listrik validasi")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "tower_learning.png", dpi=120)
    plt.close(fig)
    lines += ["", "![learning curves](figures/tower_learning.png)", "", "Garis = seed 0, putus-putus = seed 1, titik = seed 2.", ""]
    dec = {n: r for n, r in logs.items() if "dec" in n and any(x.get("consensus_dist") for x in r)}
    if dec:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        for n, rows in dec.items():
            v, seed = _variant(n)
            ax.plot([x["agent_steps"] / 1e6 for x in rows], [x["consensus_dist"] for x in rows], ls=("-", "--", ":")[seed % 3],
                    color=VCOL.get(v), label=n)
        ax.set(xlabel="agent-step (juta)", ylabel="jarak kuadrat ke rata-rata swarm", yscale="log",
               title="Konsensus parameter antar node edge")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "tower_consensus.png", dpi=120)
        plt.close(fig)
        lines += ["![consensus](figures/tower_consensus.png)", ""]


def fig_comfort(lines: list[str]) -> None:
    try:
        import jax.numpy as jnp

        from homeswarm.tower import comfort
    except ImportError:
        return
    cp = comfort.load()
    if cp is None:
        return
    ta = jnp.arange(18.0, 35.0, 0.25)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for ac, met, lab in ((1.0, 1.1, "ber-AC, duduk"), (0.0, 1.1, "ventilasi alami, duduk"), (1.0, 3.2, "ber-AC, gym (met 3.2)")):
        ax.plot(ta, comfort.p_dissat(cp, ta, 60.0, 0.1, met, 0.5, 28.0, ac), label=lab)
    ax.set(xlabel="suhu udara (°C)", ylabel="P(tidak puas)", title="ComfortNet (ASHRAE DB II), RH 60%, T luar 28 °C")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "tower_comfortnet.png", dpi=120)
    plt.close(fig)
    lines += ["", "![ComfortNet](figures/tower_comfortnet.png)", ""]


def variants_of(summary: dict) -> dict:
    """ET2 per-variant block (seeds pooled); older summaries without it → one 'variant' per policy."""
    if summary.get("variants"):
        return summary["variants"]
    return {n: {"runs": [n], "n_seeds": 1, "monetised_rel_iqm_ci": v["monetised_rel_iqm_ci"],
                "towerscore_iqm_ci": v["towerscore_iqm_ci"], "p_better_than_ref_monetised": v["p_better_than_ref_monetised"],
                "seed_spread": [v["monetised_rel_iqm_ci"][0]], "kpi_mean": v["kpi_mean"]} for n, v in summary["policies"].items()}


def variant_table(V: dict) -> list[str]:
    rows = ["| Varian | Seed | Total termoneter vs smart-RBC, IQM [95% CI] | Sebaran IQM antar-seed | P(lebih baik) | TowerScore IQM | "
            "Biaya listrik/hari | Puncak kW | Tidak puas % | CO₂>1000 jam-orang | Override/hari | Tunggu lift jam-orang |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v, x in sorted(V.items(), key=lambda kv: kv[1]["monetised_rel_iqm_ci"][0]):
        k = x["kpi_mean"]
        spread = ", ".join(f"{s:.3f}" for s in x.get("seed_spread", []))
        rows.append(f"| **{v}** | {x['n_seeds']} | {ci(x['monetised_rel_iqm_ci'])} | {spread} | {100 * x['p_better_than_ref_monetised']:.0f}% | "
                    f"{x['towerscore_iqm_ci'][0]:.3f} | {rp(k['Cost_day'])} | {k['Peak_kw']:.0f} | {k['Dissat_pct']:.1f} | "
                    f"{k['IAQ_ph_day']:.0f} | {k['Override_day']:.1f} | {k['Wait_ph_day']:.1f} |")
    return rows


def V_(V: dict, name: str):
    return V.get(name, {}).get("monetised_rel_iqm_ci")


def verdict(ok) -> str:
    return "⏳ belum dijalankan" if ok is None else ("✅" if ok else "❌")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    logs = train_logs()
    runs_by_var: dict[str, list[int]] = {}
    for n in logs:
        v, sd = _variant(n)
        runs_by_var.setdefault(v, []).append(sd)
    L = ["# TowerSwarm — Hasil Eksekusi (simulasi)", "",
         f"Dihasilkan {time.strftime('%Y-%m-%d %H:%M')} oleh `scripts/tower/make_report.py`. Semua angka dari `reports/raw/tower/`. "
         "Desain: [docs/22](../docs/22-tower-ml-design.md), arsitektur swarm: [docs/24](../docs/24-tower-swarm.md). "
         "**Semua hasil berasal dari simulasi**; asumsi harga dan perilaku ditulis di docs/22 §5 & §7.", "",
         "Run training yang ditemukan: " + (", ".join(f"`{v}` (seed {', '.join(map(str, sorted(s)))})" for v, s in sorted(runs_by_var.items())) or "–"), ""]
    verdicts: list[tuple[str, str, str]] = []

    # ---------------------------------------------------------------- 1. simulator validation
    bench = jl(RAW / "bench.json")
    L += ["## 1. Validasi simulator", ""]
    if bench:
        L += ["| Gedung paralel | building-step/s | agent-step/s | agen/gedung | backend |", "|---|---|---|---|---|"]
        for t in bench["throughput"]:
            L.append(f"| {t['buildings']} | {t['building_steps_s']:,.0f} | {t['agent_steps_s']:,.0f} | {t['agents_per_building']:.0f} | {bench['backend']} |")
        L += ["", f"Tes otomatis `pytest tests/tower`: **{bench['tests']['summary']}** — tata letak gedung referensi, perbedaan split, "
              "invarian langkah (shield memproyeksikan aksi acak, tidak ada NaN, daya grid ≥ 0, tangki & SoC dalam batas, jalur evakuasi tidak pernah gelap), "
              "aksi RBC valid, ComfortNet berbentuk U, smart-RBC lebih murah dari jadwal; Hive: setiap zona tepat sekali di node-nya, spesies & masker, "
              "node mati tidak mengirim pesan, gossip menjaga rata-rata & menyusutkan jarak konsensus, update terdesentralisasi menjaga salinan tetap terpisah.", ""]
        best_tp = max(t["agent_steps_s"] for t in bench["throughput"])
        verdicts.append(("Sim ≥ 20k agent-step/s di CPU (docs/22 §1)", f"{best_tp:,.0f} agent-step/s", verdict(best_tp >= 20_000)))
    else:
        L += ["_Belum ada `bench.json` — jalankan job **Validasi simulator** di Lab (`scripts/tower/bench.py`)._", ""]
    L += ["Belum ada: validasi terhadap EnergyPlus/pengukuran gedung nyata (butuh pilot, docs/20 §6).", ""]

    # ---------------------------------------------------------------- 2. ET1
    et1 = jl(RAW / "et1_comfort.json")
    if et1:
        L += ["## 2. ET1 — ComfortNet: kenyamanan dari 109 ribu vote nyata (ASHRAE DB II)", "",
              f"Split per gedung: {et1['data']['buildings']['train']}/{et1['data']['buildings']['val']}/{et1['data']['buildings']['test']} gedung "
              f"({et1['data']['rows']['train']}/{et1['data']['rows']['val']}/{et1['data']['rows']['test']} vote). Uji = gedung yang tidak pernah dilihat.", "",
              "| Model | AUC tidak puas (\\|TSV\\|≥2) | MAE TSV | Brier | Catatan |", "|---|---|---|---|---|"]
        p = et1["pmv_ppd"]
        L.append(f"| PMV/PPD (ISO 7730) | {p['auc_dissat']:.3f} | {p['mae_tsv']:.3f} | {p['brier_dissat']:.3f} | hanya {p['n']} vote uji yang punya PMV |")
        c = et1.get("central_on_pmv_rows")
        if c:
            L.append(f"| ComfortNet terpusat, **baris yang sama dgn PMV** | {c['auc_dissat']:.3f} | {c['mae_tsv']:.3f} | {c['brier_dissat']:.3f} | perbandingan adil |")
        for k, lab in (("central", "ComfortNet terpusat"), ("fedavg", "ComfortNet **FedAvg** (klien = gedung)"), ("local_only", "Local-only (per gedung)")):
            v = et1[k]
            note = f"{v.get('clients', '')} klien, {v.get('upload_mb', 0):.0f} MB upload" if k == "fedavg" else (f"rata-rata {v.get('models')} model" if k == "local_only" else "")
            L.append(f"| {lab} | {v['auc_dissat']:.3f} | {v['mae_tsv']:.3f} | {v['brier_dissat']:.3f} | {note} |")
        L += ["", "Subset tropis-residensial di data uji kecil (±175 vote) → AUC di subset itu tidak stabil, tidak dipakai untuk klaim.", ""]
        fig_comfort(L)
        if c:
            verdicts.append(("ET1: ComfortNet > PMV/PPD (AUC, vote yang sama)", f"{c['auc_dissat']:.3f} vs {p['auc_dissat']:.3f}", verdict(c["auc_dissat"] > p["auc_dissat"])))
        verdicts.append(("ET1: FedAvg ≥ 0,95 × terpusat (AUC)", f"{et1['fedavg']['auc_dissat']:.3f} vs {et1['central']['auc_dissat']:.3f}",
                         verdict(et1["fedavg"]["auc_dissat"] >= 0.95 * et1["central"]["auc_dissat"])))
        verdicts.append(("ET1: FedAvg ≫ local-only", f"{et1['fedavg']['auc_dissat']:.3f} vs {et1['local_only']['auc_dissat']:.3f}",
                         verdict(et1["fedavg"]["auc_dissat"] > et1["local_only"]["auc_dissat"] + 0.05)))

    # ---------------------------------------------------------------- 3. ET0/ET2
    s = jl(RAW / "et2" / "summary.json") or jl(RAW / "et0" / "summary.json")
    V: dict = {}
    if s:
        V = variants_of(s)
        L += ["## 3. ET0/ET2 — baseline vs learner (gedung test unseen)", "",
              f"{s['buildings']} gedung `{s['split']}` × {s['days']} hari, seed simulasi sama untuk semua policy. Referensi = `{s['ref']}`. "
              "Total termoneter = tagihan listrik + harga eksplisit ketidaknyamanan/IAQ/visual/override/lift/EV/kolam/tangki/puncak/switch (lebih kecil lebih baik). "
              "CI = bootstrap terstratifikasi atas (seed × gedung).", "", "### 3.1 Per varian (seed digabung)", ""]
        L += variant_table(V) + [""]
        if s.get("prob_improvement"):
            L += ["**Probabilitas perbaikan** P(X < Y) pada total termoneter per gedung (gabungan seed):", "",
                  "| Pasangan | P |", "|---|---|"] + [f"| {k} | {v:.2f} |" for k, v in s["prob_improvement"].items()] + [""]
        L += ["### 3.2 Per run", ""] + policy_table(s) + ["", "### 3.3 Energi & komponen biaya", ""] + breakdown_table(s) + [""]
        learned = {v: x for v, x in V.items() if _variant(x["runs"][0])[0] in LEARNED and not v.endswith("_consensus")}
        if learned:
            best_v = min(learned, key=lambda v: learned[v]["monetised_rel_iqm_ci"][0])
            b = learned[best_v]["monetised_rel_iqm_ci"]
            verdicts.append(("ET2/RQ-T1: learner terbaik < smart-RBC (CI atas < 1)", f"`{best_v}` {ci(b)}", verdict(b[2] < 1.0)))
            n3 = [v for v in ("mfmappo", "hive", "hive_dec") if V.get(v, {}).get("n_seeds", 0) >= 3]
            verdicts.append(("Multi-seed: ≥3 seed untuk MF-MAPPO, Hive, Hive-dec", ", ".join(f"{v}: {V.get(v, {}).get('n_seeds', 0)}" for v in ("mfmappo", "hive", "hive_dec")),
                             verdict(len(n3) == 3) if any(v in V for v in ("hive", "hive_dec")) else verdict(None)))
    L += ["### 3.4 Kurva learning", ""]
    fig_learning(L)

    # ---------------------------------------------------------------- 4. swarm diagnostics
    L += ["## 4. Swarm: arsitektur & desentralisasi (docs/24)", ""]
    hd, hc, mf = V_(V, "hive_dec"), V_(V, "hive"), V_(V, "mfmappo")
    if hd or hc:
        rows = ["| Pertanyaan | Pembanding | Total vs smart-RBC (IQM [CI]) | Selisih IQM |", "|---|---|---|---|"]

        def cmp(q, a, b):
            if V_(V, a) and V_(V, b):
                d = V_(V, a)[0] - V_(V, b)[0]
                rows.append(f"| {q} | `{a}` vs `{b}` | {ci(V_(V, a))} vs {ci(V_(V, b))} | {d:+.3f} |")
                return d
            return None

        d_arch = cmp("Spesies + pesan vs kebijakan datar (arsitektur)", "hive", "mfmappo")
        d_dec = cmp("Training terdesentralisasi vs parameter bersama", "hive_dec", "hive")
        d_msg = cmp("Nilai pesan antar-area", "hive_dec", "hive_dec_nomsg")
        d_gos = cmp("Nilai gossip + federasi (swarm learning)", "hive_dec", "hive_dec_isolated")
        d_dep = cmp("Model node sendiri (deploy) vs rata-rata swarm", "hive_dec", "hive_dec_consensus")
        L += rows + [""]
        last = {n: r[-1].get("consensus_dist") for n, r in logs.items() if "dec" in n}
        if last:
            L += ["Jarak konsensus akhir (rata-rata kuadrat jarak salinan parameter ke rata-rata swarm): " +
                  ", ".join(f"`{n}` {v:.2e}" for n, v in last.items() if v is not None), ""]
        if d_arch is not None:
            verdicts.append(("Swarm spesies+pesan ≥ kebijakan datar", f"selisih IQM {d_arch:+.3f}", verdict(d_arch <= 0.005)))
        if d_dec is not None:
            verdicts.append(("Desentralisasi penuh ≈ parameter bersama (selisih ≤ 0,02)", f"{d_dec:+.3f}", verdict(d_dec <= 0.02)))
        if d_msg is not None:
            verdicts.append(("Pesan antar-area bernilai (hive_dec < nomsg)", f"{d_msg:+.3f}", verdict(d_msg < 0)))
        if d_gos is not None:
            verdicts.append(("Swarm learning bernilai (hive_dec < terisolasi)", f"{d_gos:+.3f}", verdict(d_gos < 0)))
        if d_dep is not None:
            verdicts.append(("Model per node tidak lebih buruk dari rata-rata swarm", f"{d_dep:+.3f}", verdict(d_dep <= 0.01)))
    else:
        L += ["_Varian Hive belum dilatih._ Jalankan preset **Paket mahal** di tab Eksperimen (Lab) atau "
              "`python scripts/tower/train_marl.py --variant hive_dec --seed 0` lalu ET2.", ""]
        for q in ("Swarm spesies+pesan ≥ kebijakan datar", "Desentralisasi penuh ≈ parameter bersama", "Pesan antar-area bernilai",
                  "Swarm learning bernilai (vs node terisolasi)"):
            verdicts.append((q, "–", verdict(None)))
    del mf

    # ---------------------------------------------------------------- 5–7 supervised
    et3 = jl(RAW / "et3_fdd.json")
    if et3:
        L += ["## 5. ET3 — FDD (deteksi & diagnosis kerusakan)", "",
              f"1D-CNN {et3['params']} parameter, jendela 6 jam, {et3['train_windows']} jendela latih. Uji: 16 gedung unseen × 4 hari, {et3['central']['faults']} kejadian kerusakan. "
              "Aturan alarm dikalibrasi di gedung train untuk ≤ 0,1 alarm palsu per zona-hari.", "",
              "| Regime | Macro-F1 jendela | Deteksi | Median delay (jam) | Alarm palsu / zona-hari | Diagnosis benar |", "|---|---|---|---|---|---|"]
        c = et3["central"]
        r = c["raw_argmax_rule"]
        L.append(f"| Terpusat, aturan argmax mentah | {c['macro_f1']:.3f} | {100 * r['detection_rate']:.0f}% | {r['delay_h_median']:.1f} | {r['false_alarms_per_zone_day']:.2f} | {100 * (r['diagnosis_acc'] or 0):.0f}% |")
        L.append(f"| **Terpusat, alarm terkalibrasi** (τ={c['tau']}, k={c['k']}) | {c['macro_f1']:.3f} | {100 * c['detection_rate']:.0f}% | {c['delay_h_median']:.1f} | {c['false_alarms_per_zone_day']:.3f} | {100 * (c['diagnosis_acc'] or 0):.0f}% |")
        f = et3["fedavg"]
        L.append(f"| FedAvg (klien = gedung), terkalibrasi | {f['macro_f1']:.3f} | {100 * f['detection_rate']:.0f}% | {f['delay_h_median'] or float('nan'):.1f} | {f['false_alarms_per_zone_day']:.3f} | {100 * (f.get('diagnosis_acc') or 0):.0f}% |")
        lo = et3["local"]
        L.append(f"| Local-only (rata-rata 4 gedung) | {lo['macro_f1']:.3f} | {100 * lo['detection_rate']:.0f}% | {lo['delay_h_median']:.1f} | {lo['false_alarms_per_zone_day']:.3f} | – |")
        L += ["", "Recall per kelas (terpusat): " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in c["recall"].items()), ""]
        verdicts.append(("ET3: deteksi ≥ 80% pada ≤ 0,1 alarm palsu/zona-hari", f"{100 * c['detection_rate']:.0f}% @ {c['false_alarms_per_zone_day']:.3f}",
                         verdict(c["detection_rate"] >= 0.8 and c["false_alarms_per_zone_day"] <= 0.1)))
    et4 = jl(RAW / "et4_ops_value.json")
    if et4 and "scenarios" in et4:
        L += ["## 6. ET4 — Nilai operasional FDD (rupiah)", "",
              "Dampak per kerusakan diukur dengan simulasi berpasangan (12 gedung test × 3 hari, smart-RBC, 6 zona rusak per gedung, keparahan penuh):", "",
              "| Kerusakan | Dampak total Rp/hari per kejadian | di antaranya energi Rp/hari | Δ jam-orang tidak puas/hari |", "|---|---|---|---|"]
        for c_, v in et4["impact"].items():
            L.append(f"| {c_} | {rp(v['rp_per_fault_day_mean'])} | {rp(v['energy_rp_per_fault_day'])} | {v['dissat_ph_per_fault_day']:+.3f} |")
        op = et4["et3_operating_point"]
        L += ["", "| Titik operasi alarm | τ | k (langkah) | Alarm palsu/zona-hari | Deteksi | Nilai kotor Rp/tahun | Biaya alarm Rp/tahun | **Bersih Rp/tahun** |", "|---|---|---|---|---|---|---|---|",
              f"| ET3 (target ≤0,1 alarm palsu), kunjungan teknisi Rp 100rb | {op['tau']} | {op['k']} | {op['false_alarms_per_zone_day']:.3f} | – | {rp(op['gross_rp_per_year'])} | {rp(op['false_alarm_rp_per_year'])} | {rp(op['net_rp_per_year'])} |"]
        for sc, v in et4["scenarios"].items():
            L.append(f"| optimal-nilai, {sc} (Rp {rp(v['false_alarm_rp'])}/alarm) | {v['tau']} | {v['k']} | {v['false_alarms_per_zone_day']:.4f} | {100 * v['detection_rate']:.0f}% | {rp(v['gross_rp_per_year'])} | {rp(v['false_alarm_rp_per_year'])} | {rp(v['net_rp_per_year'])} |")
        L += ["", f"Titik operasi dipilih di separuh gedung test, dilaporkan di separuh lainnya; gedung referensi {et4['public_zones']} zona publik. "
              "**Temuan:** di sim ini kerusakan peralatan area publik nyaris tidak berdampak ekonomi (AC area publik oversized, zona transit), "
              "sehingga alarm palsu dengan mudah menghapus nilai FDD. Nilai FDD nyata harus datang dari yang belum dimodelkan: "
              "kerusakan permanen peralatan (kompresor), keluhan, dan AC unit.", ""]
        verdicts.append(("ET4: FDD bernilai bersih positif (pada titik operasi ET3)", f"Rp {rp(op['net_rp_per_year'])}/tahun", verdict(op["net_rp_per_year"] > 0)))
    et5 = jl(RAW / "et5_crowdcast.json")
    if et5:
        L += ["## 7. ET5 — CrowdCast (forecast keramaian zona publik)", "", "| Model | MAE +30 mnt | MAE +60 mnt | AUC terisi +30 mnt | AUC terisi +60 mnt |", "|---|---|---|---|---|"]
        for k, v in et5.items():
            L.append(f"| {k} | {v['mae_30min']:.3f} | {v['mae_60min']:.3f} | {v['auc_occ_30min']:.3f} | {v['auc_occ_60min']:.3f} |")
        L.append("")
        best_m = min(et5["mlp_central"]["mae_30min"], et5["mlp_fedavg"]["mae_30min"])
        verdicts.append(("ET5: MAE < persistence & habit", f"{best_m:.3f} vs {et5['persistence']['mae_30min']:.3f} / {et5['habit']['mae_30min']:.3f}",
                         verdict(best_m < min(et5["persistence"]["mae_30min"], et5["habit"]["mae_30min"]))))

    # ---------------------------------------------------------------- 8–9 robustness & attribution
    e67 = jl(RAW / "et6_et7.json")
    if e67:
        runs = e67.get("runs") or [{"name": e67.get("ckpt", "run"), "ckpt": e67.get("ckpt"), "et6": e67["et6"], "et7": e67["et7"]}]
        names = [r["name"] for r in runs]
        L += ["## 8. ET6 — Ketahanan desentralisasi", "", f"{e67['buildings']} gedung test × {e67['days']} hari; node mati selama hari ke-2 "
              "(agen di node itu memakai refleks lokal smart-RBC; untuk Hive, zona di node itu juga berhenti mengirim pesan).", "",
              "| Skenario | " + " | ".join(f"`{n}` degradasi" for n in names) + " |", "|---|" + "---|" * len(names)]
        for sc in runs[0]["et6"]:
            L.append(f"| {sc} | " + " | ".join(f"{r['et6'][sc]['degradation_vs_nominal_pct']:+.1f}%" if sc in r["et6"] else "–" for r in runs) + " |")
        worst = max(v["degradation_vs_nominal_pct"] for r in runs for v in r["et6"].values())
        L += ["", "## 9. ET7 — Atribusi tuas (learner hanya untuk satu grup, sisanya smart-RBC)", "",
              "| Grup | " + " | ".join(f"`{n}` hemat Rp/hari vs RBC" for n in names) + " |", "|---|" + "---|" * len(names)]
        for g in runs[0]["et7"]:
            L.append(f"| {g} | " + " | ".join(rp(r["et7"][g]["saving_rp_day_vs_ref"]) for r in runs) + " |")
        L.append("")
        verdicts.append(("ET6: degradasi ≤ 5% saat 1 node mati / peta lossy", f"terburuk {worst:+.1f}%", verdict(worst <= 5.0)))

    # ---------------------------------------------------------------- 10. sensitivity
    e8 = jl(RAW / "et8_sensitivity.json")
    if e8:
        pols = list(next(iter(e8["scenarios"].values())))
        L += ["## 10. ET8 — Sensitivitas terhadap asumsi", "", f"{e8['buildings']} gedung test × {e8['days']} hari. Nilai = total termoneter relatif smart-RBC pada skenario yang sama (IQM).", "",
              "| Skenario | " + " | ".join(f"`{p_}`" for p_ in pols) + " |", "|---|" + "---|" * len(pols)]
        for sc, d in e8["scenarios"].items():
            L.append(f"| {sc} | " + " | ".join(f"{d[p_]['monetised_rel_rbc'][0]:.3f}" for p_ in pols) + " |")
        L += ["", "**Harga asumsi** (re-weighting saat evaluasi, tanpa simulasi ulang; policy dilatih dengan harga dasar):", "",
              "| Harga diubah | " + " | ".join(f"`{p_}`" for p_ in pols) + " |", "|---|" + "---|" * len(pols)]
        for k, d in e8["prices"].items():
            L.append(f"| {k} | " + " | ".join(f"{d[p_][0]:.3f}" for p_ in pols if p_ in d) + " |")
        L.append("")
        learned_p = [p_ for p_ in pols if p_ not in ("smart_rbc", "bms_schedule")]
        if learned_p:
            ok = all(min(d[p_]["monetised_rel_rbc"][0] for p_ in learned_p) < 1.0 for d in e8["scenarios"].values())
            verdicts.append(("ET8: learner terbaik tetap < smart-RBC di semua skenario", "lihat tabel §10", verdict(ok)))

    if not e8:
        L += ["## 10. ET8 — Sensitivitas terhadap asumsi", "", "_Belum dijalankan — job **ET8 sensitivitas asumsi** di tab Eksperimen "
              "(`scripts/tower/run_sensitivity.py`): K WBP, opt-in, PV, gelombang panas, koridor tanpa AC, dan harga kenyamanan/override/IAQ/lift._", ""]
        verdicts.append(("ET8: learner terbaik tetap < smart-RBC di semua skenario", "–", verdict(None)))

    # ---------------------------------------------------------------- 11. verdicts
    L += ["## 11. Kesimpulan & verdict hipotesis", "", "| Hipotesis / kriteria (docs/20 §5, docs/22 §6, docs/24 §7) | Hasil | Verdict |", "|---|---|---|"]
    L += [f"| {q} | {r_} | {v_} |" for q, r_, v_ in verdicts] + [""]
    n_ok = sum(v_ == "✅" for _, _, v_ in verdicts)
    n_bad = sum(v_ == "❌" for _, _, v_ in verdicts)
    n_wait = sum(v_.startswith("⏳") for _, _, v_ in verdicts)
    L += [f"**Ringkasan:** {n_ok} terpenuhi, {n_bad} tidak terpenuhi, {n_wait} menunggu eksperimen. "
          "Interpretasi naratif dan keterbatasan: [docs/23](../docs/23-tower-results.md); arsitektur swarm: [docs/24](../docs/24-tower-swarm.md).", "",
          "**Langkah berikutnya (prioritas):** (1) eksplorasi terarah untuk agen unit (AC di unit kosong belum diambil), "
          "(2) CrowdCast di dalam loop RL, (3) model keausan peralatan agar nilai FDD realistis + prototipe IR-CT AC Node, "
          "(4) neural twin + MPC sebagai pembanding, (5) sandbox HIL Docker untuk gedung (emulator perangkat per lantai), "
          "(6) pilot logging pasif satu gedung untuk kalibrasi.", ""]
    OUT.write_text("\n".join(L), encoding="utf-8")
    print("wrote", OUT, f"({len(L)} lines, {n_ok}✅ {n_bad}❌ {n_wait}⏳)")


if __name__ == "__main__":
    main()
