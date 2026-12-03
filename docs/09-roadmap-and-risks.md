# 09 — Roadmap, Deliverable & Risiko

## 1. Fase (estimasi ~22 minggu, paruh waktu)

Setiap fase menghasilkan **sesuatu yang bisa ditunjukkan** sendiri, sehingga portofolio tetap bernilai meskipun proyek berhenti di tengah.

| Fase | Minggu | Fokus | Exit criteria | Artefak portofolio |
|---|---|---|---|---|
| **0. Fondasi** | 1–2 | Repo, tooling, CI, baca literatur prioritas, download dataset, belanja hardware MVP | CI hijau; dataset terunduh + checksum; hardware dipesan | README + docs (sudah ada) |
| **1. Simulator** | 3–6 | L0 GridHome, lalu L1 (termal, cahaya, okupan dari CASAS, sensor, jaringan), validasi, scenario suite, RBC baseline (E0) | Semua tes validasi §5 dokumen 04 lulus; E0 selesai | Blog #1: "Membangun simulator smart home tropis" + GIF visualisasi |
| **2. MARL** | 7–10 | PPO terpusat, IPPO, MAPPO, QMIX; E1–E4; Home Field Map di sim; E5, E8, E9 | MAPPO > RBC sesuai target; kurva Pareto komunikasi | Blog #2: "MARL vs rule-based"; plot utama |
| **3. Persepsi & FL** | 11–13 | Loader CASAS/ARAS, teacher/student, Flower FedAvg/FedProx/gossip, FedDF; E7, E7b | Gossip ≈ FedAvg; student int8 siap | Blog #3: "Federated learning tanpa server" |
| **4. Edge & runtime** | 14–16 | Firmware ESP32 (sensor + TFLM + last-layer FT), runtime peer (Zenoh, CRDT, shield, placement), Tuya bridge, HIL (L3); E13, E8-HIL | Demo HIL: cabut 1 Pi → failover < 5 detik; benchmark ESP32 | Video demo #1 (HIL + dashboard) |
| **5. Rumah nyata** | 17–20 | 5a: logging pasif 2 minggu + kalibrasi twin; 5b: shadow mode; 5c: kontrol aktif bertahap (lampu → gorden → AC); E10, E12, E14 | Shadow agreement ≥ 80%; 0 pelanggaran shield; aktif ≥ 1 minggu | Video demo #2 (rumah nyata) |
| **6. Ekstensi & penulisan** | 21–22 | (Opsional) LLM goal translator E17, hierarkis E6, CityLearn E14b; laporan teknis, polishing repo | Laporan teknis final | Technical report (PDF) + blog #4 + post LinkedIn |

```mermaid
gantt
  dateFormat  YYYY-MM-DD
  title HomeSwarm (perkiraan, mulai Des 2026)
  section Fondasi
  Fase 0 Fondasi           :f0, 2026-12-01, 14d
  section Sim & MARL
  Fase 1 Simulator         :f1, after f0, 28d
  Fase 2 MARL              :f2, after f1, 28d
  section Persepsi & Edge
  Fase 3 Persepsi & FL     :f3, after f1, 21d
  Fase 4 Edge & Runtime    :f4, after f2, 21d
  section Real
  Fase 5 Rumah nyata       :f5, after f4, 28d
  Fase 6 Ekstensi & tulis  :f6, after f5, 14d
```

> Fase 3 bisa berjalan paralel dengan Fase 2 (berbeda domain). Logging pasif Fase 5a **sebaiknya dimulai lebih awal**, segera setelah sensor node pertama jadi di Fase 4, karena data nyata butuh waktu untuk terkumpul.

## 2. Backlog awal (Fase 0–1, dipecah menjadi task)

> Status eksekusi (2026-11-19): lihat [17 — Catatan Implementasi](17-implementation-notes.md) dan [reports/RESULTS.md](../reports/RESULTS.md). Catatan: unduh ARAS/UK-DALE masih manual (`scripts/data/download_others.py`); env inti fungsional gaya JaxMARL + wrapper PettingZoo `homeswarm/sim/pz_env.py` (lulus `parallel_api_test`); visualizer GIF belum (dashboard web sebagai gantinya).

- [x] Init repo: `uv init`, ruff, mypy, pytest, pre-commit, GitHub Actions
- [x] `scripts/download_casas.py`, `download_aras.py`, `download_ukdale_subset.py`, `download_epw.py` + checksum
- [x] `homeswarm/sim/thermal.py` + tes energy balance & free-floating
- [x] `homeswarm/sim/light.py` (GHI dari EPW)
- [x] `homeswarm/sim/house_gen.py` + 3 preset tipe rumah + preset rumah uji
- [x] `homeswarm/sim/occupants.py`: fit semi-Markov dari CASAS (notebook eksplorasi dulu)
- [x] `homeswarm/sim/sensors.py` + fault injector
- [x] `homeswarm/sim/network.py` (delay queue, loss, crash)
- [x] `homeswarm/core/field_map.py` + property-based tests
- [x] `homeswarm/core/shield.py` + unit tests aturan
- [x] `homeswarm/sim/env.py` PettingZoo ParallelEnv + `parallel_api_test`
- [x] `homeswarm/agents/rbc.py` + E0
- [ ] Visualizer: render denah + heatmap map per waktu (GIF untuk README)
- [x] Benchmark throughput sim

## 3. Deliverable portofolio akhir

1. **Repo GitHub** yang rapi: README dengan GIF/diagram, docs, `make reproduce-e1` untuk mereproduksi hasil utama.
2. **Technical report** (8–12 halaman, gaya paper): motivasi, related work (dari dokumen 01), sistem, eksperimen, hasil, keterbatasan.
3. **Video demo** 3–5 menit: (a) dashboard Home Field Map live, (b) lampu/gorden/AC beradaptasi, (c) **cabut Pi → rumah tetap jalan**, (d) override → sistem belajar.
4. **Model card** untuk policy dan model persepsi (data, batasan, metrik).
5. Seri blog (3–4 tulisan) dan ringkasan LinkedIn.
6. (Opsional) Rilis **HomeSwarm-Sim** sebagai paket pip terpisah, berguna untuk komunitas dan menjadi bukti engineering.

## 4. Risiko & mitigasi

| # | Risiko | Dampak | Kemungkinan | Mitigasi |
|---|---|---|---|---|
| R1 | MARL tidak konvergen atau tidak mengalahkan RBC | Tinggi | Sedang | Mulai dari L0 dan 2 zona; reward shaping bertahap; MAPPO dengan default yang teruji; laporkan hasil negatif dengan jujur (tetap bernilai) |
| R2 | Simulator terlalu mudah atau tidak realistis | Tinggi | Sedang | Validasi L2 EnergyPlus; statistik okupansi vs dataset; benchmark CityLearn sebagai jangkar eksternal |
| R3 | Sim-to-real gap besar | Tinggi | Tinggi | Kode `core/` identik; kalibrasi twin; domain randomization; shadow mode sebelum aktif; mulai dari aktuator berisiko rendah (lampu) |
| R4 | Tuya tidak stabil (firmware update, local key berubah, protokol 3.4/3.5) | Sedang | Sedang | Abstraksi `tuya_bridge`; pilih perangkat yang sudah teruji di komunitas; opsi Zigbee/ESPHome sebagai cadangan |
| R5 | AC via IR open-loop (state tidak diketahui) | Sedang | Tinggi | Estimasi state dari daya plug + dinamika suhu; reset state berkala; model ini juga disimulasikan |
| R6 | Flash ESP32 aus karena on-device training | Sedang | Sedang | Bobot di RAM/PSRAM, checkpoint ≤ 1×/jam, wear leveling, hitung write per hari (E13) |
| R7 | Pi overheating / SD card korup | Sedang | Sedang | Active cooler, SSD, read-only rootfs untuk peer, monitor `soc_temp` |
| R8 | Scope creep (LLM, kamera, multi-rumah, blockchain) | Tinggi | Tinggi | Non-goals di dokumen 00; ekstensi hanya di Fase 6; setiap fase punya exit criteria |
| R9 | Mengganggu penghuni (AI "menyebalkan") | Tinggi | Sedang | Override selalu menang; hold time; kill switch; rollout bertahap; ukur Override/day |
| R10 | Waktu compute training tidak cukup | Sedang | Rendah | Sim vektor/JAX; Colab/Kaggle; mengecilkan rumah dan horison |
| R11 | Privasi penghuni | Tinggi | Rendah | Lihat dokumen 08: tanpa kamera atau audio tersimpan, data lokal, persetujuan |
| R12 | Kompleksitas sistem terdistribusi (bug konsistensi) | Sedang | Sedang | CRDT dengan tes properti; fault injection di sim **dan** HIL; logging HLC untuk replay |

## 5. Keputusan yang masih terbuka (dibahas di Fase 0)

- [ ] Peer A: **Pi 5 + AI HAT** vs **Orange Pi 5** vs **Jetson Orin Nano**. Pertimbangannya ekosistem vs performa NPU vs harga.
- [ ] Tuya WiFi vs Zigbee untuk perangkat baru yang dibeli.
- [x] ~~NumPy vs JAX untuk L1.~~ **Diputuskan: JAX** (ADR-008, [14](14-rl-algorithms.md) §7), karena Sable/Mava, PQN, dan JaxMARL membutuhkan env JAX.
- [ ] Tarif eksperimen: flat (realistis Indonesia) dan TOU (untuk menunjukkan DR). Usulan: laporkan keduanya.
- [ ] Jumlah zona rumah uji nyata (3 vs 4–5) sesuai budget hardware.
