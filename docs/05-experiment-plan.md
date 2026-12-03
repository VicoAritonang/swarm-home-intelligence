# 05 — Rencana Eksperimen

> Protokol operasional (HomeScore, HPO DEHB, seed, budget, setup FL/TinyML/HIL/rumah nyata) dan eksperimen tambahan **E18–E23** (LLM reward shaping, SOTA shoot-out, curriculum PLR, world model, forecaster, offline fine-tune) ada di [16 — Setup Eksperimen](16-experiment-setup.md). Jika ada perbedaan dengan dokumen ini, dokumen 16 yang berlaku.

## 1. Protokol umum

- **Seeds:** minimal 5 seed training per konfigurasi, dan 10 untuk hasil utama. Evaluasi dijalankan pada split `test-iid` dan `test-ood` (100 rumah × 7 hari) dengan seed evaluasi tetap.
- **Pelaporan:** mean ± 95% CI (bootstrap), dan **IQM** dengan stratified bootstrap (gaya `rliable`) untuk agregasi lintas rumah. Learning curve vs env-steps dan vs wall-clock.
- **Uji statistik:** Welch t-test atau Mann-Whitney U untuk pasangan utama, dengan koreksi Holm untuk perbandingan ganda.
- **Budget yang sama:** semua metode RL dibandingkan pada jumlah env-step yang sama (misalnya 50M step-agen), dan tuning hyperparameter memakai budget trial yang sama (Optuna, 20 trial).
- **Normalisasi:** skor dinormalisasi terhadap Rule-Based Controller (RBC), mengikuti CityLearn: `score = metric_agent / metric_RBC` (< 1 lebih baik untuk cost-like).
- **Tracking:** setiap run mencatat git commit, config Hydra lengkap, versi sim, dan hash dataset (MLflow/W&B).

## 2. Metrik

### 2.1 Metrik tujuan rumah
| Metrik | Definisi |
|---|---|
| `E_kwh` | Total energi listrik per rumah per hari |
| `Cost` | Σ energi × tarif |
| `Peak` | Rata-rata daya puncak harian (15-menit) |
| `TDH` | Thermal discomfort degree-hours (hanya saat okupansi) |
| `VDH` | Visual discomfort (Σ \|log(lux/target)\| · jam okupansi) |
| `Override/day` | Jumlah override penghuni per hari (proxy annoyance) |
| `Anticipation@arrival` | % kedatangan ke zona yang sudah nyaman dalam ≤ 2 menit |
| `Switch/day` | Jumlah perubahan aktuator (kesehatan perangkat dan kenyamanan) |
| `Shield%` | % aksi yang dimodifikasi shield |
| `AnomalyF1` | F1 deteksi skenario anomali |

### 2.2 Metrik sistem terdistribusi
| Metrik | Definisi |
|---|---|
| `Bytes/agent/min` | Overhead komunikasi (pesan + CRDT + gossip) |
| `Latency_p50/p99` | Sensor event → aktuasi (HIL dan nyata) |
| `Failover_s` | Waktu dari node mati sampai agen aktif kembali |
| `Δperf_fault` | Degradasi skor selama fault dibanding tanpa fault |
| `RAM/CPU/Temp` | Per node, untuk inferensi dan training |
| `Train_wall` | Waktu training per ronde di Pi |
| `Energy_J/inference` | Konsumsi energi ESP32 per inferensi (diukur dengan INA219/power profiler) |

### 2.3 Metrik ML persepsi
Macro-F1 aktivitas, F1 presence, ECE (kalibrasi), akurasi per-zona (fairness antar-zona), akurasi pasca-kuantisasi, dan jumlah ronde komunikasi sampai target.

## 3. Daftar eksperimen

> Format: **Q** pertanyaan · **H** hipotesis · **Setup** · **Baseline/Varian** · **Metrik utama** · **Kriteria sukses**

### Blok A — Kontrol MARL (RQ1)

**E0 — Baseline suite**
- Q: Seberapa kuat baseline non-ML?
- Setup: L1, test-iid.
- Varian: (a) RBC "Home Assistant style" (lampu ikut motion dengan timeout 5 menit, AC thermostat 25 °C saat okupansi), (b) RBC terjadwal, (c) MPC terpusat dengan model sim sempurna (oracle upper-bound), (d) random.
- Output: tabel referensi dan normalisasi untuk semua eksperimen berikutnya.

**E1 — Struktur kontrol: terpusat vs independen vs CTDE**
- H: MAPPO (CTDE) ≥ PPO terpusat pada kualitas akhir di rumah ≥ 5 zona, dan > IPPO pada koordinasi (anticipation, peak).
- Varian: PPO single-agent terpusat, IPPO, **MAPPO**, QMIX.
- Metrik: skor ternormalisasi (Cost, TDH, VDH, Override), sample efficiency.
- Sukses: MAPPO mengalahkan RBC ≥ 15% energi pada TDH setara.

**E1b — Granularitas agen (ablation ADR-001)**
- Varian: agen per ruangan vs agen per perangkat.
- H: per ruangan lebih sample-efficient; per perangkat lebih fleksibel tetapi credit assignment lebih sulit.

**E2 — Parameter sharing & GNN**
- Varian: tanpa sharing, sharing + one-hot zona, sharing + embedding zona, **GNN (GATv2) policy**.
- H: GNN memberi kinerja setara di iid dan jauh lebih baik di ood (lihat E14).

**E3 — Reward shaping: individual vs tim (α)**
- Sweep α ∈ {0, 0.25, 0.5, 0.75, 1}, dengan dan tanpa `r_team` peak.
- H: α ≈ 0.5 optimal. α = 1 (egois) menaikkan peak; α = 0 lambat belajar.

**E4 — CMDP Lagrangian vs penalty tetap**
- H: Lagrangian mencapai TDH ≤ ε secara konsisten dengan energi lebih rendah daripada tuning w_th manual.

### Blok B — Koordinasi & swarm (RQ2, RQ3)

**E5 — Medium koordinasi**
- Varian: (a) tanpa komunikasi, (b) **Home Field Map (CRDT) tanpa decay**, (c) **map + decay**, (d) TarMAC-lite (pesan terpelajar), (e) map + TarMAC.
- Sweep bandwidth: {0, 64, 256, 1024} byte/agen/menit.
- H: map + decay memberi sebagian besar keuntungan koordinasi dengan byte minimal; TarMAC menambah sedikit pada anticipation.
- Metrik: Anticipation@arrival, Peak, Bytes/agent/min, dan kurva Pareto skor vs byte.

**E8 — Robustness terhadap fault**
- Skenario: SC-05 (node crash), SC-06 (partisi), sweep packet loss {0, 5, 15, 30}%, sensor dropout {0, 1, 5}%.
- Varian arsitektur: **terpusat** (semua agen di 1 Pi, mati = berhenti), **desentral tanpa failover**, **desentral + failover HRW**.
- H: desentral + failover menurun ≤ 10% saat 1/3 node mati; terpusat > 50%.
- Juga diuji: policy dilatih **dengan** fault injection vs **tanpa** (robust training).

**E9 — Stigmergy decay rate**
- Sweep λ (half-life 30 detik – 30 menit) per field.
- H: ada sweet spot. λ terlalu kecil membuat agen tertipu data basi (stuck sensor); λ terlalu besar membuat map kehilangan memori.

**E15 — Learned map fusion (GNN estimator)**
- H: GNN estimator menurunkan error okupansi di zona tanpa sensor ≥ 30% dibanding interpolasi naif, dan meningkatkan skor kontrol di rumah dengan sensor jarang.

### Blok C — Federated / decentralized learning (RQ4, RQ5)

**E7 — Strategi agregasi persepsi**
- Data: CASAS/ARAS dipartisi per ruangan dan per rumah (non-IID), ditambah data sim.
- Varian: lokal-saja, terpusat (upper bound), FedAvg, FedProx, **gossip** (push-pull, k = 1/2 tetangga), gossip + kuantisasi 8-bit.
- Metrik: macro-F1, ronde sampai target, byte total, fairness per-zona.
- H: gossip ≈ FedAvg (selisih ≤ 2 poin F1) tanpa server; lokal-saja tertinggal ≥ 5 poin.
- Tambahan: churn (node offline acak 20%) untuk melihat ketahanan gossip.

**E7b — Federated distillation lintas tier**
- Varian: FedAvg (arsitektur sama, kecil), FedMD, **FedDF**.
- H: FedDF memungkinkan teacher Pi besar + student ESP32 kecil dengan F1 student ≥ FedAvg-kecil.

**E13 — TinyML on-device**
- Ukur pada ESP32-S3 nyata: RAM peak, flash, latensi, energi/inferensi, akurasi float32 vs int8.
- On-device fine-tune last-layer: akurasi setelah N sampel lokal, waktu per update, dan **jumlah tulis flash per hari** (bandingkan dengan budget endurance).
- Sukses: ≤ 200 KB RAM, ≤ 50 ms, degradasi int8 ≤ 2 poin F1.

**E13b (opsional) — Split learning ESP32 → Pi**
- Ukur byte aktivasi, akurasi, dan risiko rekonstruksi (serangan inversi sederhana) pada berbagai titik split.

**E16 (opsional) — DP pada gossip**
- Trade-off F1 vs ε ∈ {∞, 8, 4, 1}.

### Blok D — Adaptasi & manusia (RQ6)

**E10 — Adaptasi preferensi dari override**
- Setup: SC-09; penghuni dengan preferensi tersembunyi yang jauh dari prior.
- Varian: tanpa M8, M8 LinUCB, **M8 Thompson**, fine-tune RA penuh (online PPO).
- Metrik: Override/day vs hari ke-n, regret komfort.
- H: Thompson menurunkan override ≥ 40% dalam 14 hari sim; fine-tune RA penuh lebih lambat dan tidak stabil.

**E6 (opsional) — Hierarkis (mode manager)**
- H: manajer mode memperbaiki perilaku jangka panjang (pre-cooling, sleep routine) dengan sample efficiency lebih baik.

**E17 (opsional) — LLM goal translator**
- 200 perintah uji (ID/EN). Metrik: akurasi JSON valid, akurasi semantik, latensi di Pi 5, dan % ditolak shield.

### Blok E — Generalisasi & sim-to-real (RQ7)

**E14 — Generalisasi layout**
- Train di rumah prosedural 3–6 zona; uji di 7–8 zona (ood), iklim lain, dan preset rumah nyata.
- Varian: MLP-shared vs GNN.
- H: GNN ≤ 10% degradasi ood; MLP gagal atau perlu retrain.

**E14b — Benchmark CityLearn**
- Jalankan Energy Agent (dan varian MARL) pada CityLearn Challenge dataset standar; laporkan skor resmi vs baseline RBC dan hasil yang dipublikasikan.
- Tujuan: kredibilitas eksternal untuk portofolio.

**E12 — Sim-to-real**
- Tahap: (1) kalibrasi digital twin, (2) fine-tune dengan domain randomization, (3) **shadow mode 2 minggu**, (4) kontrol aktif terbatas (lampu + gorden dulu, AC terakhir).
- Varian offline: policy sim murni, sim + kalibrasi, sim + kalibrasi + IQL fine-tune dari log nyata.
- Metrik shadow: agreement dengan aksi penghuni/RBC, prediksi komfort vs aktual, dan jumlah aksi yang akan diblok shield.
- Metrik aktif: Override/day, energi (dibandingkan minggu baseline RBC dengan normalisasi cuaca *degree-days*).

## 4. Urutan & dependensi

```mermaid
flowchart LR
  E0 --> E1 --> E2 --> E14
  E1 --> E3 --> E4
  E1 --> E5 --> E9 --> E15
  E5 --> E8
  E7 --> E7b --> E13 --> E13b
  E1 --> E10
  E14 --> E12
  E8 --> E12
  E13 --> E12
  E1 -.-> E14b
  E10 -.-> E6 -.-> E17
```

## 5. Estimasi compute

| Eksperimen | Perkiraan | Hardware |
|---|---|---|
| E0–E5, E8–E9 (sim L1) | ~10–30 jam GPU/CPU total, dengan vektor 256 rumah | Laptop/PC dengan GPU (atau Colab/Kaggle) |
| E7, E7b | ~5–10 jam | PC GPU + simulasi Flower |
| E13 | Pengukuran fisik | ESP32-S3 + power meter |
| E8 (HIL), E12 | Waktu nyata (minggu) | Pi cluster + rumah |

> Training MARL utama **tidak** dilakukan di Pi. Pi menjalankan inferensi, training kecil (persepsi, bandit, fine-tune offline singkat), dan dipakai untuk mengukur kelayakan training on-prem. Ini sesuai dengan narasi "learner node" untuk ronde malam yang kecil. Jika ingin membuktikan training penuh on-prem, jalankan E1 skala kecil (3 zona, 2M step) di Pi 5 dan laporkan wall-clock-nya.

## 6. Template laporan per eksperimen

```markdown
## E<id> — <judul>
- Commit / config: <hash> / <path>
- Hipotesis:
- Setup (sim level, split, seeds, budget):
- Hasil (tabel + plot):
- Uji statistik:
- Kesimpulan: H diterima/ditolak, karena ...
- Ancaman validitas:
- Next step:
```
