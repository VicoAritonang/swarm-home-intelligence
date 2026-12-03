# 11 — Model Zoo (Desain Detail Semua Model)

Dokumen ini adalah spesifikasi teknis untuk **setiap model** di HomeSwarm. Ringkasan konsep ada di [03](03-ml-approach.md). Algoritma RL dibahas detail di [14](14-rl-algorithms.md).

## 0. Peta model

```mermaid
flowchart LR
  subgraph ESP32["ESP32-S3 (per sensor node)"]
    M1[M1 Presence Fusion]
    M2e[M2-S Activity Student]
    M3[M3 Sound Event]
    M9a[M9-L Anomaly AE lokal]
  end
  subgraph Pi["Compute peers (Pi)"]
    M2t[M2-T Activity Teacher<br/>layout-agnostic]
    M4[M4 Occupancy Forecaster]
    M5[M5 Thermal Twin<br/>RC + residual]
    M5b[M5b Load/Weather Forecaster]
    M13[M13 AC State Estimator]
    M6[M6 Room Agent Policy]
    M7[M7 Energy Agent]
    M8[M8 Preference Bandit]
    M9b[M9-H Routine Anomaly]
    M10[M10 Shield]
    M11[M11 Goal Translator LLM]
  end
  M1 & M2e & M3 --> MAP[(Home Field Map)]
  M2t & M4 & M13 & M9b --> MAP
  MAP --> M6 & M7
  M5 & M5b --> M7
  M8 --> M6
  M11 --> M6
  M6 & M7 --> M10 --> ACT[Aktuator]
  M5 -.training/sim.-> M6
```

## 1. Ringkasan ukuran dan target deploy

| ID | Model | Params | Format deploy | Target | Budget latensi | Frekuensi |
|---|---|---|---|---|---|---|
| M1 | Presence fusion | ~8–15k | TFLite int8 | ESP32-S3 | ≤ 10 ms | 1 Hz |
| M2-S | Activity student (per node) | ~20–40k | TFLite int8 | ESP32-S3 | ≤ 30 ms | tiap 15 detik |
| M2-T | Activity teacher (home-level) | ~1–3M | ONNX fp16/int8 | Pi 5 (+NPU opsional) | ≤ 100 ms | tiap 15 detik |
| M3 | Sound event (opsional) | ~25–60k | TFLite int8 | ESP32-S3 | ≤ 50 ms | 1 Hz |
| M4 | Occupancy/transition forecaster | ~50–150k | ONNX | Pi | ≤ 20 ms | tiap 1 menit |
| M5 | Thermal twin (RC + residual MLP) | ~10 param fisik/zona + ~5k | NumPy/JAX | Pi (learner) + sim | — | fit malam hari |
| M5b | Load & weather forecaster | LightGBM / TTM ~1M | Python | Pi | ≤ 1 detik | tiap 15 menit |
| M13 | AC state estimator | HMM / GBDT kecil | Python | Pi | ≤ 5 ms | tiap 10 detik |
| M6 | Room Agent policy (actor) | ~80–250k | ONNX fp32/fp16 | Pi | ≤ 10 ms | tiap 1 menit + event |
| M6-C | Critic terpusat | ~0.5–3M | — | Training only | — | — |
| M7 | Energy Agent | ~50–200k (atau MPC) | ONNX / solver | Pi | ≤ 200 ms | tiap 5–15 menit |
| M8 | Preference model | O(d²) per user/var | NumPy | Pi | ≤ 1 ms | per override |
| M9-L | Anomaly AE lokal | ~3–8k | TFLite int8 | ESP32 | ≤ 10 ms | tiap 1 menit |
| M9-H | Routine anomaly | pakai M4 + IsolationForest | Python | Pi | ≤ 50 ms | tiap 5 menit |
| M10 | Shield | rules (+ cost model opsional) | Python | Semua peer | ≤ 1 ms | tiap aksi |
| M11 | Goal translator | 1–3B (Q4) | GGUF llama.cpp | Pi 5 | ≤ 5 detik | on-demand |
| M12 | Sensor text encoder | ~30–120M | offline | Laptop (sekali) | — | sekali saat setup |

---

## 2. Spesifikasi per model

### M1 — Presence Fusion (ESP32-S3)
- **Tujuan:** `p(presence)` dan `n_people ∈ {0, 1, 2, 3+}` per zona, termasuk orang diam (membaca, tidur), sesuatu yang tidak bisa dideteksi PIR.
- **Input (jendela 3 detik @ 10 Hz → tensor 30 × 24):**
  - LD2410 *engineering mode*: energi bergerak per gate (9 gate × 0.75 m) + energi statis per gate (9) = 18
  - Jarak target bergerak dan statis (2), PIR bit (1), Δlux (1), RMS mic (1), flag pintu (1)
- **Arsitektur:** 1D depthwise-separable CNN: `Conv1D(24→16,k5) → DSConv(16→32,k5,s2) → DSConv(32→32,k3,s2) → GAP → Dense(32→16) → heads {presence: sigmoid, count: softmax(4)}`.
- **Loss:** BCE + CE (bobot 1:0.5), focal γ = 2 untuk kelas jarang (3+).
- **Data:** (1) sim (sinyal LD2410 sintetis dari posisi orang di sim), (2) **koleksi sendiri** dengan sesi berlabel (tap "aku di sini/keluar" di app web, ~10 jam per zona), (3) label lemah dari pintu + kontinuitas.
- **Baseline:** flag built-in LD2410, OR(PIR, LD2410), Logistic Regression, LightGBM pada fitur agregat.
- **Metrik:** F1 presence (terutama *stationary presence*), MAE count, false-off rate (lampu mati saat orang ada adalah error terparah).
- **Kompresi:** QAT int8; target arena TFLM ≤ 40 KB.

### M2 — Activity Recognition (teacher–student, layout-agnostic)
**Kelas (taksonomi HomeSwarm, K = 10):** `sleep, hygiene, toilet, cook, eat, work_study, relax_tv, enter_leave, idle_other, away`.

**M2-T Teacher (Pi):**
- **Input:** urutan 64 event sensor terakhir (gaya CASAS), plus embedding node dari M2-S.
  - Tiap event = `[sensor_text_emb(M12) ‖ value_emb ‖ Δt_emb(log-bucket) ‖ zone_emb ‖ time_of_day_emb]`.
  - **Layout-agnostic trick:** sensor direpresentasikan oleh *embedding deskripsi teks* ("motion sensor di dapur dekat kompor"), bukan ID. Dengan begitu model yang dilatih di rumah CASAS dapat ditransfer ke rumah kita tanpa retrain penuh. Ide ini mengikuti TDOST dan kerja layout-robust 2025 (lihat [01](01-literature-review.md) §10).
- **Arsitektur:** Transformer encoder 4 layer, d = 128, 4 head, pre-LN, CLS token → MLP head (K) + head "zona" (multi-label).
- **Pretraining:** contrastive SimCLR gaya AttCLHAR (augmentasi: drop event 10–20%, jitter waktu, mask sensor, crop) pada gabungan CASAS (beberapa rumah) dan ARAS.
- **Fine-tune:** supervised (CE + label smoothing 0.1) di CASAS → *federated* di rumah sendiri (lihat [03](03-ml-approach.md) §3).
- **Baseline:** Random Forest + fitur jendela (baseline klasik CASAS), BiLSTM, Transformer tanpa pretraining, Transformer dengan ID sensor (bukan teks).

**M2-S Student (ESP32):**
- **Input:** fitur lokal node 60 detik (hitungan event per sensor lokal, energi mmWave per gate rata-rata, lux, ΔT, kelas M3).
- **Arsitektur:** MLP 3 layer (64-64-32) → embedding 32-d (dikirim ke map) + head K lokal.
- **Training:** distilasi dari M2-T (KL, T = 2–4) + CE pada label. Last-layer bisa di-fine-tune on-device (lihat [16](16-experiment-setup.md) §7).
- **Metrik:** macro-F1, per-class F1, ECE, akurasi per zona, gap student–teacher.

### M3 — Sound Event Detection (opsional, privasi-ketat)
- **Input:** log-mel 40 × 49 (1 detik, 16 kHz). Dihitung di ESP32 dan **tidak pernah disimpan atau dikirim**.
- **Kelas:** `silence, speech, tv_music, kitchen (sizzle/blender/kettle), water_running, door, footsteps, alarm_like`.
- **Arsitektur:** DS-CNN gaya keyword spotting (4 blok, 64 channel) ~25–60k param.
- **Data:** ESC-50, subset FSD50K (pilih klip berlisensi sesuai), ditambah augmentasi noise rumah.
- **Output ke sistem:** hanya probabilitas kelas (8 float). Kelas `speech` hanya menjadi sinyal okupansi; isi ucapan tidak pernah diproses.

### M4 — Occupancy & Transition Forecaster
- **Input:** riwayat 120 menit (step 1 menit) per zona: `occupancy_p, activity_probs[K], door events`, ditambah fitur waktu dan persona embedding opsional.
- **Output:** `p(occupied_z, t+h)` untuk h ∈ {5, 15, 30, 60} menit, dan `p(next_zone | currently in z)`.
- **Arsitektur:** GNN-GRU. GATv2 1 layer di atas home graph per timestep, lalu GRU 64 temporal, lalu head per horizon. Baseline: GRU per zona, histogram per jam ("kebiasaan"), dan Markov orde-1.
- **Loss:** BCE (multi-horizon), CE (next zone).
- **Metrik:** Brier score, AUROC, reliability diagram, *lead time* rata-rata prediksi kedatangan.
- **Dipakai oleh:** observasi M6 (antisipasi pre-cooling), M9-H (surprise = NLL).

### M5 — Thermal Digital Twin
- **Struktur:** 2R2C per zona + coupling antar-zona (persamaan di [15](15-simulation-spec.md) §3).
- **Parameter yang di-fit per zona:** `C_a, C_m, R_am, R_ao, R_aj, k_solar(orientasi), k_internal, AC_capacity, COP curve (a, b)`.
- **Fitting:** (1) least squares multi-step (simulasi 6–24 jam, bukan one-step) dengan `scipy.optimize.least_squares`/JAX + Adam, (2) opsional Bayesian (NumPyro) untuk posterior. Posterior inilah yang menjadi **rentang domain randomization**.
- **Residual:** MLP 2 × 32 untuk memprediksi `ΔT_residual` dari [T, T_out, GHI, curtain, ac_power, jam], aktif hanya jika RMSE fisik > 0.5 °C.
- **Metrik:** RMSE 1 jam dan 6 jam, bias saat AC ON vs OFF.
- **Varian lanjutan (opsional, E21):** *learned world model* graph-based (gaya Graph Dreamer / MARIE) dari log nyata, dipakai untuk Dyna-style policy improvement.

### M5b — Load & Weather Forecaster
- **Target:** daya rumah total 24 jam ke depan (15 menit), suhu luar dan GHI 6 jam ke depan.
- **Input:** riwayat 7 hari, kalender, forecast Open-Meteo (koreksi bias lokal).
- **Kandidat (dibandingkan):**
  1. **LightGBM** dengan lag features. Pendekatan ini kuat dan dipakai solusi juara CityLearn 2023 (HKUST).
  2. **TinyTimeMixer (TTM, ~1M param)**, fine-tune.
  3. **Chronos-Bolt Tiny/Mini** atau **Chronos-2** zero-shot (baseline foundation model; cek apakah muat di Pi).
  4. Seasonal naive (baseline wajib).
- **Metrik:** MAE, sMAPE, CRPS (jika probabilistik), skill vs seasonal naive.

### M13 — AC State Estimator (masalah nyata: IR open-loop)
- **Masalah:** AC dikontrol lewat IR, sehingga tidak ada umpan balik state. Remote fisik penghuni juga bisa mengubah AC tanpa diketahui sistem.
- **Input:** daya plug AC (jika AC lewat smart plug yang dipantau) atau CT clamp, laju perubahan suhu dan RH zona, serta perintah IR terakhir.
- **Model:** HMM 4 state `{off, fan_only, cooling_compressor_on, cooling_idle}` atau LightGBM pada jendela 2 menit. Setpoint diestimasi dari suhu plateau.
- **Output:** state AC probabilistik ke map, plus flag "desync" yang memicu re-send perintah IR.

### M6 — Room Agent Policy (inti MARL)
- **Input:** observasi entitas (lihat [15](15-simulation-spec.md) §6). Representasi **set/graph**:
  - Node entitas: zona sendiri, tetangga (≤ 4), perangkat di zona (≤ 6), dan token global (waktu, harga, preferensi).
- **Arsitektur actor (untuk MAPPO/HAPPO):**
  ```text
  entity encoders (MLP 2×64, per tipe entitas, LayerNorm)
   → GATv2 2 layer (d=64, 4 head) di atas graf lokal (zona–tetangga–perangkat)
   → pool (attention ke token zona sendiri)
   → GRU(64)                         # memori untuk observabilitas parsial
   → factored action heads per perangkat (categorical) + masking dari M10
  ```
  - Kondisi preferensi: vektor bobot objektif `w` (dim 6) di-FiLM ke hidden sebelum GRU, sehingga **satu policy bisa menghasilkan banyak trade-off**.
- **Critic (training only):** state global penuh dari sim (semua zona + ground truth okupansi). Dipakai blok residual **SimbaV2-style** (hyperspherical normalization) ukuran 256–512, dengan value normalization.
- **Arsitektur untuk Sable/MAT:** encoder entitas yang sama, lalu sequence model atas agen (retention untuk Sable). Lihat [14](14-rl-algorithms.md).
- **Ekspor:** actor + GRU ke ONNX; GRU hidden state direplikasi lewat CRDT untuk failover.

### M7 — Energy Agent
- **Observasi:** forecast M5b, daya total, tarif/TOU, antrian beban deferrable (deadline, durasi, daya), SoC baterai (jika skenario PV+baterai), agregat comfort debt semua zona.
- **Aksi:** `shadow_price_level ∈ {0..6}` (multiplier tarif 0.5×–3×) + keputusan start untuk tiap beban deferrable + (opsional) charge/discharge baterai.
- **Kandidat:** (1) rule (π = tarif), (2) **MPC** (horizon 6–24 jam, cvxpy/OSQP, memakai M5 + M5b), (3) PPO/HASAC sebagai agen heterogen di dalam MARL, (4) TD-MPC2 (opsional).
- **Catatan:** literatur CityLearn menunjukkan solusi MPC dan hierarkis sangat kuat (juara 2023 adalah CHESCA, hierarkis). **MPC wajib menjadi baseline** dan kandidat serius.

### M8 — Preference Model (contextual Bayesian)
- **Variabel:** offset setpoint suhu, target lux per aktivitas, preferensi CCT, toleransi gorden.
- **Model:** Bayesian linear regression per (penghuni/zona, variabel): `y = θᵀφ(x) + ε`, dengan `φ = [1, sin/cos jam, aktivitas one-hot, T_out, is_weekend]`. Prior θ ~ N(μ₀ dari ecobee DYD/default SNI, Σ₀).
- **Update:** posterior closed-form setiap override. **Thompson sampling** untuk eksplorasi kecil (misalnya mencoba setpoint +0.5 °C saat penghuni toleran).
- **Varian:** neural-linear (fitur dari M2-T embedding) dan LinUCB.
- **Metrik:** regret komfort, override/hari vs waktu, kalibrasi posterior.

### M9 — Anomaly Detection
- **M9-L (ESP32):** dense autoencoder 16-8-16 pada vektor fitur per menit. Skor = error rekonstruksi dengan threshold adaptif (EWMA quantile). Dilatih secara federated.
- **M9-H (Pi):** (a) *routine surprise* = NLL event teramati di bawah M4, (b) Isolation Forest pada fitur harian (pola konsumsi, jam bangun), (c) rule khusus keamanan (pintu terbuka saat `away`).
- **Evaluasi:** anomali tersuntik di sim (SC-07, SC-10, sensor stuck, konsumsi abnormal) serta anomali sintetis di data nyata. Metrik: AUPRC, F1, waktu deteksi.

### M10 — Shield
- Aturan keras (lihat [03](03-ml-approach.md) §5) dalam bentuk **tabel aturan deklaratif** (YAML) agar bisa diaudit dan diuji unit.
- **Opsional riset:** *learned cost model* atau graph control barrier function (gaya AAMAS 2026) untuk constraint komfort. Ini hanya penasihat; aturan keras tetap berlaku.

### M11 — Goal Translator (opsional)
- **Kandidat model:** LLM instruct kecil 1–3B yang mendukung Bahasa Indonesia, terkuantisasi Q4 (GGUF) untuk llama.cpp. **Pilih versi terbaru saat Fase 6** dan bandingkan 2–3 kandidat.
- **Constrained decoding:** grammar JSON (GBNF) sesuai skema goal.
- **Fallback cepat:** intent classifier kecil (fastText atau encoder multilingual kecil) untuk ~30 perintah umum.
- **Data evaluasi:** 500 perintah sintetis ID/EN (dibuat LLM besar, diverifikasi manual) dan subset EdgeWisePersona untuk rutinitas.

### M12 — Sensor Text Encoder (offline)
- Sentence-embedding multilingual kecil dijalankan **sekali** untuk setiap deskripsi sensor. Hasilnya disimpan sebagai tabel embedding (dim 384 → proyeksi 32) di setiap peer.

---

## 3. Matriks data → model

| Model | Pretrain | Fine-tune / train | Label |
|---|---|---|---|
| M1 | Sim | Data sendiri | Sesi berlabel + lemah |
| M2-T | CASAS + ARAS (contrastive) | CASAS supervised → FL rumah sendiri | Label dataset + konfirmasi penghuni |
| M2-S | — | Distilasi dari M2-T | Soft label |
| M3 | ESC-50 / FSD50K | Rekaman fitur lokal (bukan audio) | Dataset |
| M4 | Sim + CASAS | Log map rumah sendiri | Self-supervised (masa depan = label) |
| M5 | Prior fisika | Log 2–4 minggu | Self-supervised |
| M5b | REFIT / UK-DALE (profil) | Log daya sendiri | Self-supervised |
| M6, M7 | Sim (prosedural, PLR) | Sim terkalibrasi + offline log | Reward |
| M8 | ecobee DYD (prior), SmartSense (pola kontrol) | Override online | Override |
| M9 | Sim (anomali tersuntik) | FL rumah sendiri | Unsupervised |
| M11 | — | (opsional) LoRA kecil | Perintah sintetis |

## 4. Konvensi model

- Semua model punya **model card** (`reports/model_cards/Mxx.md`): data, metrik, batasan, versi.
- Nama artefak: `Mxx-<variant>-<semver>-<gitsha>.{onnx,tflite,gguf}` + `manifest.json` (hash, metrik gate, signature).
- Setiap model ESP32 harus lulus **TFLM op-compat check** (semua operator didukung esp-tflite-micro + ESP-NN) sebelum training panjang.
