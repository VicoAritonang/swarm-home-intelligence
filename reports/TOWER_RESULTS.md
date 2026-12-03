# TowerSwarm — Hasil Eksekusi (simulasi)

Dihasilkan 2026-12-03 10:16 oleh `scripts/tower/make_report.py`. Semua angka dari `reports/raw/tower/`. Desain: [docs/22](../docs/22-tower-ml-design.md), arsitektur swarm: [docs/24](../docs/24-tower-swarm.md). **Semua hasil berasal dari simulasi**; asumsi harga dan perilaku ditulis di docs/22 §5 & §7.

Run training yang ditemukan: `ippo` (seed 0), `mfmappo` (seed 0)

## 1. Validasi simulator

| Gedung paralel | building-step/s | agent-step/s | agen/gedung | backend |
|---|---|---|---|---|
| 8 | 3,135 | 317,425 | 101 | cpu |
| 32 | 1,991 | 190,705 | 96 | cpu |

Tes otomatis `pytest tests/tower`: **11 passed in 55.76s** — tata letak gedung referensi, perbedaan split, invarian langkah (shield memproyeksikan aksi acak, tidak ada NaN, daya grid ≥ 0, tangki & SoC dalam batas, jalur evakuasi tidak pernah gelap), aksi RBC valid, ComfortNet berbentuk U, smart-RBC lebih murah dari jadwal; Hive: setiap zona tepat sekali di node-nya, spesies & masker, node mati tidak mengirim pesan, gossip menjaga rata-rata & menyusutkan jarak konsensus, update terdesentralisasi menjaga salinan tetap terpisah.

Belum ada: validasi terhadap EnergyPlus/pengukuran gedung nyata (butuh pilot, docs/20 §6).

## 2. ET1 — ComfortNet: kenyamanan dari 109 ribu vote nyata (ASHRAE DB II)

Split per gedung: 476/102/102 gedung (54893/13879/9766 vote). Uji = gedung yang tidak pernah dilihat.

| Model | AUC tidak puas (\|TSV\|≥2) | MAE TSV | Brier | Catatan |
|---|---|---|---|---|
| PMV/PPD (ISO 7730) | 0.593 | 0.905 | 0.164 | hanya 3921 vote uji yang punya PMV |
| ComfortNet terpusat, **baris yang sama dgn PMV** | 0.637 | 0.796 | 0.158 | perbandingan adil |
| ComfortNet terpusat | 0.660 | 0.850 | 0.171 |  |
| ComfortNet **FedAvg** (klien = gedung) | 0.695 | 0.857 | 0.169 | 276 klien, 93 MB upload |
| Local-only (per gedung) | 0.513 | 1.055 | 0.200 | rata-rata 12 model |

Subset tropis-residensial di data uji kecil (±175 vote) → AUC di subset itu tidak stabil, tidak dipakai untuk klaim.


![ComfortNet](figures/tower_comfortnet.png)

## 3. ET0/ET2 — baseline vs learner (gedung test unseen)

32 gedung `test_iid` × 7 hari, seed simulasi sama untuk semua policy. Referensi = `smart_rbc`. Total termoneter = tagihan listrik + harga eksplisit ketidaknyamanan/IAQ/visual/override/lift/EV/kolam/tangki/puncak/switch (lebih kecil lebih baik). CI = bootstrap terstratifikasi atas (seed × gedung).

### 3.1 Per varian (seed digabung)

| Varian | Seed | Total termoneter vs smart-RBC, IQM [95% CI] | Sebaran IQM antar-seed | P(lebih baik) | TowerScore IQM | Biaya listrik/hari | Puncak kW | Tidak puas % | CO₂>1000 jam-orang | Override/hari | Tunggu lift jam-orang |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **mfmappo** | 1 | 0.910 [0.905, 0.915] | 0.910 | 100% | 0.831 | 3.298.844 | 206 | 18.3 | 38 | 0.0 | 26.2 |
| **ippo** | 1 | 0.915 [0.910, 0.920] | 0.915 | 100% | 0.914 | 3.326.972 | 213 | 18.4 | 38 | 0.0 | 25.8 |
| **smart_rbc** | 1 | 1.000 [1.000, 1.000] | 1.000 | 0% | 1.000 | 3.600.905 | 366 | 17.9 | 50 | 66.9 | 36.0 |
| **bms_schedule** | 1 | 1.142 [1.113, 1.181] | 1.142 | 0% | 1.500 | 5.125.269 | 344 | 18.0 | 121 | 0.0 | 25.8 |
| **noop** | 1 | 1.184 [1.153, 1.225] | 1.184 | 0% | 8.017 | 3.082.183 | 203 | 20.9 | 214 | 0.0 | 114.9 |

**Probabilitas perbaikan** P(X < Y) pada total termoneter per gedung (gabungan seed):

| Pasangan | P |
|---|---|
| ippo<mfmappo | 0.48 |

### 3.2 Per run

| Policy | Total termoneter vs smart-RBC, IQM [95% CI] | P(lebih baik) | Biaya listrik/hari (Rp) | kWh/hari | Puncak kW | Tidak puas jam-orang/hari (%) | IAQ jam-orang | Visual jam-orang | Override/hari | Tunggu lift jam-orang | AC unit kosong kWh | Switch/hari |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bms_schedule | 1.142 [1.113, 1.181] | 0% | 5.125.269 | 4153 | 344 | 774 (18.0%) | 121 | 17.1 | 0.0 | 25.8 | 44 | 16 |
| smart_rbc | 1.000 [1.000, 1.000] | 0% | 3.600.905 | 3024 | 366 | 770 (17.9%) | 50 | 10.7 | 66.9 | 36.0 | 31 | 1429 |
| noop | 1.184 [1.153, 1.225] | 0% | 3.082.183 | 2492 | 203 | 916 (20.9%) | 214 | 303.6 | 0.0 | 114.9 | 46 | 6 |
| ippo_s0 | 0.915 [0.910, 0.920] | 100% | 3.326.972 | 2692 | 213 | 788 (18.4%) | 38 | 13.7 | 0.0 | 25.8 | 46 | 63 |
| mfmappo_s0 | 0.910 [0.905, 0.915] | 100% | 3.298.844 | 2660 | 206 | 786 (18.3%) | 38 | 9.1 | 0.0 | 26.2 | 46 | 112 |

### 3.3 Energi & komponen biaya

| Policy | AC unit | AC publik | Lampu | Fan/vent | EV | Pompa | Lift | PV (produksi) | PV terbuang |
|---|---|---|---|---|---|---|---|---|---|
| bms_schedule | 1430 | 769 | 675 | 289 | 108 | 38 | 175 | 489 | 0 |
| smart_rbc | 1463 | 390 | 171 | 21 | 108 | 38 | 159 | 489 | 0 |
| noop | 1486 | 0 | 61 | 18 | 94 | 37 | 127 | 489 | 1 |
| ippo_s0 | 1490 | 57 | 140 | 40 | 94 | 37 | 175 | 489 | 0 |
| mfmappo_s0 | 1487 | 61 | 119 | 33 | 94 | 45 | 163 | 489 | 0 |

**Komponen biaya termoneter (Rp/hari)**

| Policy | Energi | Kenyamanan | IAQ | Visual | Override | Lift | EV | Kolam | Tangki | Puncak | Switch | **Total** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bms_schedule | 5.125.269 | 4.641.250 | 303.461 | 68.365 | 0 | 206.744 | 0 | 0 | 0 | 187.621 | 2.463 | 10.535.173 |
| smart_rbc | 3.600.905 | 4.622.227 | 123.851 | 42.770 | 267.554 | 287.845 | 0 | 0 | 0 | 50.827 | 214.398 | 9.210.376 |
| noop | 3.082.183 | 5.496.204 | 534.630 | 1.214.390 | 0 | 919.023 | 0 | 0 | 0 | 470 | 871 | 11.247.770 |
| ippo_s0 | 3.326.972 | 4.730.067 | 94.276 | 54.675 | 0 | 206.744 | 0 | 0 | 0 | 1.602 | 9.468 | 8.423.804 |
| mfmappo_s0 | 3.298.844 | 4.714.195 | 95.351 | 36.385 | 0 | 209.424 | 0 | 0 | 0 | 753 | 16.830 | 8.371.781 |

### 3.4 Kurva learning


![learning curves](figures/tower_learning.png)

Garis = seed 0, putus-putus = seed 1, titik = seed 2.

## 4. Swarm: arsitektur & desentralisasi (docs/24)

_Varian Hive belum dilatih._ Jalankan preset **Paket mahal** di tab Eksperimen (Lab) atau `python scripts/tower/train_marl.py --variant hive_dec --seed 0` lalu ET2.

## 5. ET3 — FDD (deteksi & diagnosis kerusakan)

1D-CNN 18054 parameter, jendela 6 jam, 195712 jendela latih. Uji: 16 gedung unseen × 4 hari, 273 kejadian kerusakan. Aturan alarm dikalibrasi di gedung train untuk ≤ 0,1 alarm palsu per zona-hari.

| Regime | Macro-F1 jendela | Deteksi | Median delay (jam) | Alarm palsu / zona-hari | Diagnosis benar |
|---|---|---|---|---|---|
| Terpusat, aturan argmax mentah | 0.503 | 99% | 0.0 | 4.56 | 60% |
| **Terpusat, alarm terkalibrasi** (τ=0.8, k=24) | 0.503 | 71% | 2.5 | 0.097 | 84% |
| FedAvg (klien = gedung), terkalibrasi | 0.465 | 52% | 3.4 | 0.096 | 84% |
| Local-only (rata-rata 4 gedung) | 0.294 | 56% | 5.9 | 0.372 | – |

Recall per kelas (terpusat): normal 75%, filter_clog 27%, refrigerant_leak 43%, sensor_drift 95%, damper_stuck 12%, lamp_failure 99%

## 6. ET4 — Nilai operasional FDD (rupiah)

Dampak per kerusakan diukur dengan simulasi berpasangan (12 gedung test × 3 hari, smart-RBC, 6 zona rusak per gedung, keparahan penuh):

| Kerusakan | Dampak total Rp/hari per kejadian | di antaranya energi Rp/hari | Δ jam-orang tidak puas/hari |
|---|---|---|---|
| filter_clog | 276 | 412 | -0.023 |
| refrigerant_leak | 2.586 | 2.794 | -0.035 |
| sensor_drift | 2.233 | 2.383 | -0.025 |
| damper_stuck | 31.351 | -488 | +0.111 |
| lamp_failure | -1.107 | -3.958 | -0.013 |

| Titik operasi alarm | τ | k (langkah) | Alarm palsu/zona-hari | Deteksi | Nilai kotor Rp/tahun | Biaya alarm Rp/tahun | **Bersih Rp/tahun** |
|---|---|---|---|---|---|---|---|
| ET3 (target ≤0,1 alarm palsu), kunjungan teknisi Rp 100rb | 0.8 | 24 | 0.083 | – | 845.642 | 157.112.893 | -156.267.251 |
| optimal-nilai, remote_check (Rp 25.000/alarm) | 0.99 | 96 | 0.0000 | 44% | 415.929 | 0 | 415.929 |
| optimal-nilai, site_visit (Rp 100.000/alarm) | 0.99 | 96 | 0.0000 | 44% | 415.929 | 0 | 415.929 |

Titik operasi dipilih di separuh gedung test, dilaporkan di separuh lainnya; gedung referensi 52 zona publik. **Temuan:** di sim ini kerusakan peralatan area publik nyaris tidak berdampak ekonomi (AC area publik oversized, zona transit), sehingga alarm palsu dengan mudah menghapus nilai FDD. Nilai FDD nyata harus datang dari yang belum dimodelkan: kerusakan permanen peralatan (kompresor), keluhan, dan AC unit.

## 7. ET5 — CrowdCast (forecast keramaian zona publik)

| Model | MAE +30 mnt | MAE +60 mnt | AUC terisi +30 mnt | AUC terisi +60 mnt |
|---|---|---|---|---|
| persistence | 0.358 | 0.436 | 0.879 | 0.849 |
| habit | 0.497 | 0.497 | 0.915 | 0.916 |
| mlp_central | 0.225 | 0.231 | 0.989 | 0.988 |
| mlp_fedavg | 0.256 | 0.275 | 0.985 | 0.983 |

## 8. ET6 — Ketahanan desentralisasi

16 gedung test × 3 hari; node mati selama hari ke-2 (agen di node itu memakai refleks lokal smart-RBC; untuk Hive, zona di node itu juga berhenti mengirim pesan).

| Skenario | `reports/raw/tower/train/mfmappo_s0/best.npz` degradasi |
|---|---|
| nominal | +0.0% |
| floor_peer_down_1d | +0.4% |
| core_peer_down_1d | +1.6% |
| map_loss_30pct | -0.0% |

## 9. ET7 — Atribusi tuas (learner hanya untuk satu grup, sisanya smart-RBC)

| Grup | `reports/raw/tower/train/mfmappo_s0/best.npz` hemat Rp/hari vs RBC |
|---|---|
| public | 510.507 |
| units | 290.129 |
| plant | 123.391 |
| public+units+plant | 974.702 |

## 10. ET8 — Sensitivitas terhadap asumsi

_Belum dijalankan — job **ET8 sensitivitas asumsi** di tab Eksperimen (`scripts/tower/run_sensitivity.py`): K WBP, opt-in, PV, gelombang panas, koridor tanpa AC, dan harga kenyamanan/override/IAQ/lift._

## 11. Kesimpulan & verdict hipotesis

| Hipotesis / kriteria (docs/20 §5, docs/22 §6, docs/24 §7) | Hasil | Verdict |
|---|---|---|
| Sim ≥ 20k agent-step/s di CPU (docs/22 §1) | 317,425 agent-step/s | ✅ |
| ET1: ComfortNet > PMV/PPD (AUC, vote yang sama) | 0.637 vs 0.593 | ✅ |
| ET1: FedAvg ≥ 0,95 × terpusat (AUC) | 0.695 vs 0.660 | ✅ |
| ET1: FedAvg ≫ local-only | 0.695 vs 0.513 | ✅ |
| ET2/RQ-T1: learner terbaik < smart-RBC (CI atas < 1) | `mfmappo` 0.910 [0.905, 0.915] | ✅ |
| Multi-seed: ≥3 seed untuk MF-MAPPO, Hive, Hive-dec | mfmappo: 1, hive: 0, hive_dec: 0 | ⏳ belum dijalankan |
| Swarm spesies+pesan ≥ kebijakan datar | – | ⏳ belum dijalankan |
| Desentralisasi penuh ≈ parameter bersama | – | ⏳ belum dijalankan |
| Pesan antar-area bernilai | – | ⏳ belum dijalankan |
| Swarm learning bernilai (vs node terisolasi) | – | ⏳ belum dijalankan |
| ET3: deteksi ≥ 80% pada ≤ 0,1 alarm palsu/zona-hari | 71% @ 0.097 | ❌ |
| ET4: FDD bernilai bersih positif (pada titik operasi ET3) | Rp -156.267.251/tahun | ❌ |
| ET5: MAE < persistence & habit | 0.225 vs 0.358 / 0.497 | ✅ |
| ET6: degradasi ≤ 5% saat 1 node mati / peta lossy | terburuk +1.6% | ✅ |
| ET8: learner terbaik tetap < smart-RBC di semua skenario | – | ⏳ belum dijalankan |

**Ringkasan:** 7 terpenuhi, 2 tidak terpenuhi, 6 menunggu eksperimen. Interpretasi naratif dan keterbatasan: [docs/23](../docs/23-tower-results.md); arsitektur swarm: [docs/24](../docs/24-tower-swarm.md).

**Langkah berikutnya (prioritas):** (1) eksplorasi terarah untuk agen unit (AC di unit kosong belum diambil), (2) CrowdCast di dalam loop RL, (3) model keausan peralatan agar nilai FDD realistis + prototipe IR-CT AC Node, (4) neural twin + MPC sebagai pembanding, (5) sandbox HIL Docker untuk gedung (emulator perangkat per lantai), (6) pilot logging pasif satu gedung untuk kalibrasi.
