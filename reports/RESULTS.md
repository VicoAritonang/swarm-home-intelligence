# HomeSwarm — Hasil Eksekusi

Dihasilkan 2026-11-19 03:21 oleh `scripts/make_report.py`. HomeSwarm-Sim **v1.1.0**. Semua angka dari `reports/raw/`.

## 1. Validasi simulator (docs/04 §5)

### Throughput (docs/15 §12)

| Rumah paralel | house-step/s | agent-step/s | backend |
|---|---|---|---|
| 16 | 22,070 | 107,592 | cpu |
| 64 | 21,174 | 98,262 | cpu |

Target CPU laptop ≥ 20k agent-step/s → **lulus**. Target GPU (≥1M) tidak diuji (tidak ada GPU NVIDIA).

Tes otomatis (`pytest tests/sim`): keseimbangan energi (<1 %), free-floating (redaman + lag), stabilitas dt untuk 120 rumah, determinisme bit-exact CPU, invariansi padding, mask aksi dihormati, reward 0 saat rumah kosong, KS-test durasi aktivitas vs CASAS Aruba. Validasi L2 terhadap EnergyPlus **belum** (butuh Sinergym/EnergyPlus).

## 2. M5 digital twin (persiapan kalibrasi Fase 5)

Zona Z2 (kamar, AC#1 dengan plug monitor), log level-sensor 7 hari → fit 2R2C multi-step (6 jam).
RMSE train 1 jam/6 jam: 0.442/0.433 °C; **holdout 1 jam/6 jam: 0.521/0.506 °C** (gate docs/16 §9 ≤ 0.7 °C → lulus).

## 3. E0 — baseline (test_iid, 100 rumah × 7 hari)

| Policy | HomeScore IQM [95% CI] | kWh/hari | Biaya/hari (Rp) | Puncak W | TDH °C·h/hari | VDH/hari | Override/hari | Switch/hari | Antisipasi % |
|---|---|---|---|---|---|---|---|---|---|
| rbc_ha | 1.000 [1.000, 1.000] | 12.77 | 18999 | 1912 | 13.44 | 27.74 | 12.6 | 131 | 22.5 |
| rbc_sched | 1.208 [1.171, 1.249] | 12.53 | 18779 | 1993 | 14.80 | 30.50 | 20.9 | 37 | 19.7 |
| random | 2.396 [2.240, 2.577] | 17.26 | 25463 | 2152 | 21.36 | 37.32 | 68.9 | 7895 | 17.8 |
| noop | 1.051 [1.023, 1.080] | 14.42 | 21479 | 1876 | 14.98 | 30.96 | 8.8 | 0 | 34.0 |

## 4. E1 — terpusat vs IPPO vs MAPPO (CTDE)

| Policy | HomeScore IQM [95% CI] | kWh/hari | Biaya/hari (Rp) | Puncak W | TDH °C·h/hari | VDH/hari | Override/hari | Switch/hari | Antisipasi % |
|---|---|---|---|---|---|---|---|---|---|
| rbc_ha | 1.000 [1.000, 1.000] | 12.77 | 18999 | 1912 | 13.44 | 27.74 | 12.6 | 131 | 22.5 |
| mappo_s0 | 1.389 [1.300, 1.492] | 10.59 | 15712 | 1834 | 19.56 | 30.36 | 27.4 | 1205 | 15.3 |
| mappo_s1 | 1.591 [1.469, 1.720] | 10.58 | 15638 | 1835 | 17.59 | 30.05 | 44.6 | 1058 | 17.5 |
| ippo_s0 | 1.418 [1.326, 1.515] | 11.15 | 16569 | 1817 | 15.71 | 29.59 | 35.0 | 1065 | 18.2 |
| ippo_s1 | 1.354 [1.265, 1.449] | 10.17 | 15117 | 1809 | 18.88 | 28.71 | 28.8 | 884 | 14.6 |
| central_s0 | 1.940 [1.788, 2.113] | 11.12 | 16515 | 1793 | 18.63 | 34.40 | 62.8 | 368 | 11.3 |
| central_s1 | 1.960 [1.811, 2.119] | 10.76 | 16031 | 1782 | 20.51 | 35.10 | 60.2 | 527 | 15.7 |

**Agregat per varian (2 seed × 100 rumah test_iid × 7 hari):**

| Varian | HomeScore IQM [95% CI] | P(lebih baik dari RBC) | Δ energi vs RBC | Δ TDH vs RBC | Δ override vs RBC |
|---|---|---|---|---|---|
| mappo | 1.482 [1.400, 1.561] | 11% rumah | -17.1% | +38.1% | +186.0% |
| ippo | 1.386 [1.317, 1.455] | 8% rumah | -16.5% | +28.6% | +153.1% |
| central | 1.949 [1.839, 2.069] | 1% rumah | -14.3% | +45.5% | +388.3% |

**Kandidat deploy — MAPPO 24M agent-step + shaping `w_sw=0.2`** (dipilih karena kedipan lampu terlihat di val; bukan bagian perbandingan E1 yang setara-budget):

| Policy | HomeScore IQM [95% CI] | kWh/hari | Biaya/hari (Rp) | Puncak W | TDH °C·h/hari | VDH/hari | Override/hari | Switch/hari | Antisipasi % |
|---|---|---|---|---|---|---|---|---|---|
| rbc_ha | 1.000 [1.000, 1.000] | 12.77 | 18999 | 1912 | 13.44 | 27.74 | 12.6 | 131 | 22.5 |
| mappo_wsw02_s2 | 1.136 [1.088, 1.189] | 11.36 | 16854 | 1840 | 15.12 | 28.55 | 17.8 | 194 | 19.9 |

Gate deploy (val, 50 rumah × 7 hari): HomeScore IQM 1.054 [0.998, 1.115] vs ambang 1.0 → **tidak lolos → shadow mode**.

![E1 learning curves](figures/e1_learning.png)

## 5. E8 — robustness (sim) & E5/E9 — map

| Skenario | Arsitektur | Policy | HomeScore vs RBC (sama skenario) | TDH/hari | Override/hari | Agen aktif % | Failover |
|---|---|---|---|---|---|---|---|
| sc01 | central | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc01 | central | mappo_wsw02_s2 | 1.132 | 8.70 | 11.7 | 100.0 | 0.0 |
| sc01 | failover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc01 | failover | mappo_wsw02_s2 | 1.129 | 8.71 | 11.8 | 100.0 | 0.0 |
| sc01 | nofailover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc01 | nofailover | mappo_wsw02_s2 | 1.129 | 8.71 | 11.8 | 100.0 | 0.0 |
| sc05 | central | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc05 | central | mappo_wsw02_s2 | 1.132 | 8.70 | 11.7 | 100.0 | 0.0 |
| sc05 | failover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc05 | failover | mappo_wsw02_s2 | 1.129 | 8.71 | 11.8 | 100.0 | 0.0 |
| sc05 | nofailover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc05 | nofailover | mappo_wsw02_s2 | 1.129 | 8.71 | 11.8 | 100.0 | 0.0 |
| sc05a | central | rbc_ha | 1.000 | 6.41 | 8.4 | 95.8 | 0.0 |
| sc05a | central | mappo_wsw02_s2 | 1.127 | 8.61 | 11.5 | 95.8 | 0.0 |
| sc05a | failover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 8.0 |
| sc05a | failover | mappo_wsw02_s2 | 1.129 | 8.71 | 11.7 | 100.0 | 8.0 |
| sc05a | nofailover | rbc_ha | 1.000 | 6.41 | 8.5 | 96.7 | 0.0 |
| sc05a | nofailover | mappo_wsw02_s2 | 1.126 | 8.66 | 11.5 | 96.7 | 0.0 |
| sc06 | central | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc06 | central | mappo_wsw02_s2 | 1.132 | 8.70 | 11.7 | 100.0 | 0.0 |
| sc06 | failover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc06 | failover | mappo_wsw02_s2 | 1.119 | 8.68 | 11.6 | 100.0 | 0.0 |
| sc06 | nofailover | rbc_ha | 1.000 | 6.37 | 8.3 | 100.0 | 0.0 |
| sc06 | nofailover | mappo_wsw02_s2 | 1.119 | 8.68 | 11.6 | 100.0 | 0.0 |
| sc07 | central | rbc_ha | 1.000 | 5.90 | 13.5 | 100.0 | 0.0 |
| sc07 | central | mappo_wsw02_s2 | 1.236 | 11.30 | 25.3 | 100.0 | 0.0 |
| sc07 | failover | rbc_ha | 1.000 | 5.90 | 13.5 | 100.0 | 0.0 |
| sc07 | failover | mappo_wsw02_s2 | 1.228 | 11.14 | 24.9 | 100.0 | 0.0 |
| sc07 | nofailover | rbc_ha | 1.000 | 5.90 | 13.5 | 100.0 | 0.0 |
| sc07 | nofailover | mappo_wsw02_s2 | 1.228 | 11.14 | 24.9 | 100.0 | 0.0 |

**Sweep packet loss / sensor dropout (test_iid 32 rumah × 2 hari):**

| Kondisi | Policy | TDH/hari | VDH/hari | Override/hari | kWh/hari |
|---|---|---|---|---|---|
| loss0 | rbc_ha | 8.88 | 31.00 | 12.6 | 11.71 |
| loss0 | mappo_wsw02_s2 | 9.61 | 32.91 | 16.2 | 10.09 |
| loss5 | rbc_ha | 8.89 | 31.02 | 12.6 | 11.72 |
| loss5 | mappo_wsw02_s2 | 9.61 | 32.94 | 16.4 | 10.00 |
| loss15 | rbc_ha | 8.89 | 30.96 | 12.8 | 11.72 |
| loss15 | mappo_wsw02_s2 | 9.69 | 32.82 | 16.6 | 10.05 |
| loss30 | rbc_ha | 8.91 | 30.71 | 12.9 | 11.71 |
| loss30 | mappo_wsw02_s2 | 9.56 | 32.95 | 16.7 | 10.04 |
| dropout0 | rbc_ha | 8.89 | 31.01 | 12.6 | 11.71 |
| dropout0 | mappo_wsw02_s2 | 9.55 | 32.93 | 16.4 | 10.06 |
| dropout1 | rbc_ha | 8.89 | 31.01 | 12.6 | 11.71 |
| dropout1 | mappo_wsw02_s2 | 9.55 | 32.93 | 16.4 | 10.06 |
| dropout5 | rbc_ha | 8.88 | 31.01 | 12.6 | 11.71 |
| dropout5 | mappo_wsw02_s2 | 9.56 | 32.93 | 16.4 | 10.05 |

#### E5 — medium koordinasi (map mode, evaluasi-time)

| Varian | Policy | HomeScore vs RBC | TDH/hari | Override/hari | Antisipasi % |
|---|---|---|---|---|---|
| map0 | rbc_ha | 1.000 | 8.89 | 12.6 | 23.5 |
| map0 | mappo_wsw02_s2 | 1.147 | 10.02 | 15.3 | 24.6 |
| map1 | rbc_ha | 1.000 | 8.89 | 12.6 | 23.5 |
| map1 | mappo_wsw02_s2 | 1.136 | 9.61 | 16.3 | 24.1 |
| map2 | rbc_ha | 1.000 | 8.89 | 12.6 | 23.5 |
| map2 | mappo_wsw02_s2 | 1.134 | 9.55 | 16.4 | 23.9 |

#### E9 — half-life decay map (SC-07, PIR stuck)

| Varian | Policy | HomeScore vs RBC | TDH/hari | Override/hari | Antisipasi % |
|---|---|---|---|---|---|
| hl30 | rbc_ha | 1.000 | 5.90 | 13.5 | 11.4 |
| hl30 | mappo_wsw02_s2 | 1.229 | 11.28 | 24.8 | 13.2 |
| hl120 | rbc_ha | 1.000 | 5.90 | 13.5 | 11.4 |
| hl120 | mappo_wsw02_s2 | 1.224 | 11.22 | 24.8 | 13.2 |
| hl300 | rbc_ha | 1.000 | 5.90 | 13.5 | 11.4 |
| hl300 | mappo_wsw02_s2 | 1.228 | 11.14 | 24.9 | 13.4 |
| hl900 | rbc_ha | 1.000 | 5.90 | 13.5 | 11.4 |
| hl900 | mappo_wsw02_s2 | 1.221 | 11.05 | 24.4 | 13.4 |
| hl1800 | rbc_ha | 1.000 | 5.90 | 13.5 | 11.4 |
| hl1800 | mappo_wsw02_s2 | 1.225 | 11.09 | 24.5 | 13.4 |

## 6. E7 — FedAvg vs gossip (persepsi M2)

Data: CASAS Aruba, 251,750 window train / 64,734 test (split temporal 80/20), 6 klien Dirichlet α=0.5, 25 ronde, model M2-S (13,354 parameter), seed [0, 1].

| Strategi | Macro-F1 (mean ± sd) | Total MB dipertukarkan | Ronde ke 90% F1 terpusat |
|---|---|---|---|
| central | 0.724 ± 0.014 | 0.0 | [2, 1] |
| local_only | 0.532 ± 0.009 | 0.0 | [None, None] |
| fedavg | 0.691 ± 0.004 | 16.02 | [12, 10] |
| fedprox_mu0.01 | 0.687 ± 0.027 | 16.02 | [16, 14] |
| fedavg_churn20 | 0.666 ± 0.046 | 12.71 | [16, 10] |
| gossip_ring | 0.649 ± 0.009 | 16.02 | [13, None] |
| gossip_random | 0.654 ± 0.021 | 16.02 | [18, 21] |
| gossip_random_int8 | 0.666 ± 0.006 | 4.02 | [17, 25] |
| gossip_random_churn20 | 0.636 ± 0.015 | 13.03 | [24, 24] |

## 7. E13 — student int8 untuk ESP32-S3

Teacher: 96,522 parameter, macro-F1 0.743.

| Student | Param | F1 fp32 | F1 int8 | Turun (poin) | Flash int8 | Arena int8 | Latensi int8 host |
|---|---|---|---|---|---|---|---|
| student_ce | 13,354 | 0.692 | 0.709 | -1.71 | 13.6 KB | 630 B | 17.0 µs |
| student_kd | 13,354 | 0.743 | 0.727 | 1.56 | 13.6 KB | 630 B | 15.82 µs |

Belum diukur (butuh ESP32-S3 fisik): ESP32-S3 latency (gate ≤ 50 ms); energy/inference (INA219); flash writes/day; TFLM op-compat check.

## 8. E10 — adaptasi preferensi (M8)

| Varian M8 | Override/hari minggu 1 | minggu 2 | Turun minggu 2 vs 1 | Turun vs tanpa adaptasi (minggu 2) |
|---|---|---|---|---|
| none | 17.68 | 17.66 | 0.1% | 0.0% |
| ema | 2.81 | 1.91 | 32.2% | 89.2% |
| linucb | 3.96 | 2.09 | 47.3% | 88.2% |
| thompson | 5.27 | 2.94 | 44.3% | 83.4% |

![E10](figures/e10_overrides.png)

## 9. HIL Docker sandbox (L3)

**Chaos suite (Docker, fault nyata):**

| Peer dibunuh (`docker kill`) | Agen yang dipegang | Failover maks (s) |
|---|---|---|
| peer_b | — | — |
| peer_a | room:Z1, room:Z2, room:Z4, room:Z5 | 3.87 |
| peer_c | energy, room:Z3 | 4.80 |

Partisi peer_c 30 s → bergabung kembali dalam 3.04 s.
Semua peer mati → node yang masuk fallback L-C: ['node-c', 'node-a', 'node-b'].

**Sesi HIL (real_home_v1, world ×30) vs sim murni dengan policy eksekusi yang sama:**

| Sesi | Menit-sim | kWh/hari HIL / sim | TDH/hari HIL / sim | VDH/hari HIL / sim | Override/hari HIL / sim | Perintah LAN/hari | Tuya p50 / p99 ms | Tick terlewat | Kesepakatan shadow |
|---|---|---|---|---|---|---|---|---|---|
| rbc | 1910 | 11.73 / 10.44 | 1.16 / 0.48 | 29.4 / 19.9 | 9.8 / 15.1 | 118 | 441 / 2542 | 218 | — |
| shadow | 1465 | 13.20 / 10.96 | 1.52 / 0.62 | 40.7 / 21.2 | 7.9 / 19.7 | 125 | 489 / 2401 | 176 | 95.5 % |

Satu sesi stokastik per baris. Pada sesi `shadow`, MAPPO mengusulkan dan RBC mengeksekusi, jadi pembanding sim memakai RBC. **Gap sim→HIL terlihat** (energi lebih tinggi, VDH ±2×, override lebih sedikit). Kandidat penyebab: (1) ±12 % tick kontrol peer_a terlewat karena polling Tuya p99 ≈ 2.4 s > 2 s per menit-sim pada ×30, (2) latensi perintah Tuya 0.1–0.8 s + retry, (3) event sensor dikonsumsi satu tick lebih lambat dibanding sim, (4) satu sesi stokastik. Langkah berikut: ulang pada ×10 dengan beberapa seed, lalu masukkan latensi/tick-miss terukur ke model jaringan sim (tujuan HIL di docs/16 §8).

## 10. Kesimpulan & verdict hipotesis

| Hipotesis / kriteria (docs/00 §6, docs/05) | Hasil | Verdict |
|---|---|---|
| E1: MAPPO hemat ≥15 % energi vs RBC pada TDH setara | energi -17 %, TDH +38 % (8M step CPU) | ❌ ditolak pada budget ini |
| E1: MAPPO ≥ PPO terpusat | IQM 1.48 vs 1.95 | ✅ |
| E1: MAPPO > IPPO (koordinasi) | IQM 1.48 vs 1.39 | ❌ tidak terlihat |
| E7: gossip ≈ FedAvg (selisih ≤ 2 poin F1) | gossip 0.654 / int8 0.666 vs FedAvg 0.691 | ❌ selisih 2.5–4 poin |
| E7: lokal-saja tertinggal ≥ 5 poin (federated +5 F1) | lokal 0.532 vs FedAvg 0.691 | ✅ |
| E13: int8 turun ≤ 2 poin, ≤ 200 KB | turun 1.56 poin, 14 KB flash + 630 B arena | ✅ (latensi/energi on-device belum diukur) |
| E10: Thompson turunkan override ≥ 40 % dalam 14 hari | −44 % (EMA sederhana justru override absolut terendah) | ✅ (dengan catatan) |
| Fase 4: cabut 1 Pi → failover < 5 s | 3.9, 4.8 s (Docker, `docker kill`) | ✅ |
| E8: desentral+failover turun ≤10 %, terpusat >50 % saat 1/3 node mati | semua arsitektur berubah < 2 %: controller saat ini hanya sedikit lebih bernilai dari fallback (no-op + override penghuni = HomeScore 1.05) | ⚠️ belum bisa diuji bermakna |
| Twin M5: RMSE holdout ≤ 0.7 °C | 0.506 °C (6 jam) | ✅ (pada log sim) |

**Interpretasi.** Infrastruktur terdesentralisasi (CRDT, HRW failover hangat, shield, registry + gate, shadow mode, sandbox perangkat) bekerja end-to-end dan memenuhi kriteria sistemnya. Sisi kontrol RL belum mengalahkan RBC pada budget CPU yang tersedia (4–12 % dari budget docs/16). Policy belajar menghemat energi tetapi menukarnya dengan komfort/override, dan hanya mendekati paritas setelah budget 3× + perbaikan shaping. Sesuai docs/14 §3, langkah berikutnya adalah tetap di MAPPO (belum lanjut ke Sable/HASAC) sampai gate lulus.

**Langkah berikutnya (prioritas):** (1) training di GPU dengan budget ≥ 50M dan episode 7 hari (eval 7 hari, training 2 hari → gap val↔test terlihat), (2) GRU + GNN actor, (3) Lagrangian TDH (E4) untuk menutup gap komfort, (4) HPO DEHB pada bobot shaping, (5) E5/E9 dilatih ulang per varian, (6) bounded-load HRW agar peer_b tidak menganggur, (7) validasi L2 EnergyPlus, (8) hardware: ESP32 untuk E13 on-device dan logging pasif Fase 5a.

Deviasi dari plan dan alasannya: [docs/17-implementation-notes.md](../docs/17-implementation-notes.md).
