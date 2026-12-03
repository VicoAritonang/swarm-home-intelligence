# 03 — Pendekatan Machine Learning (Hybrid)

## 1. Peta komponen ML

| # | Komponen | Paradigma | Di mana jalan | Input → Output |
|---|---|---|---|---|
| M1 | Presence & people counting | Supervised + fusi sensor | ESP32-S3 | mmWave gates, PIR, mic energy → `p(presence)`, `n_est` |
| M2 | Activity recognition | Self-supervised pretrain + supervised fine-tune, **federated** | Encoder di ESP32, head di Pi | Jendela event sensor 60 detik → probabilitas K aktivitas |
| M3 | Sound event detection (opsional) | Supervised, TinyML | ESP32-S3 + INMP441 | MFCC/log-mel → {door, kettle, tv, speech, silence} (tanpa simpan audio) |
| M4 | Forecaster okupansi & transisi | Sequence model (GRU/TCN kecil) | Pi | Riwayat map → `p(zone, t+15/30/60m)` |
| M5 | Thermal model (digital twin) | Gray-box sysid (RC) + residual NN | Pi (learner) | Log suhu/AC/cuaca → parameter R, C, residual |
| M6 | **Room Agent policy** | **MARL (MAPPO, CTDE)**, opsional GNN | Pi (inferensi), learner (training) | Observasi lokal + map + pesan → aksi multi-diskrit |
| M7 | Energy Agent | RL (PPO/SAC) atau MPC sebagai baseline | Pi | Daya, tarif, forecast → shadow price, jadwal deferrable |
| M8 | Preference model | Contextual bandit (LinUCB/Thompson) + Bayesian update | Pi | Konteks + override → offset preferensi per penghuni |
| M9 | Anomaly detection | Autoencoder / Isolation Forest, **federated** | ESP32 (lokal) + Pi | Pola sensor/daya → skor anomali |
| M10 | Safety shield | Rule-based + CMDP Lagrangian | Semua peer | Aksi usulan → aksi aman |
| M11 | Goal translator (opsional) | LLM lokal kecil (1–3B, quantized) + JSON schema | Pi 5 / NPU | Bahasa natural → `{mode, constraints, weights}` |

## 2. Formulasi MARL

### 2.1 Dec-POMDP
`⟨ I, S, {A_i}, T, {R_i}, {Ω_i}, O, γ ⟩` dengan:
- `I = {RA_1..RA_N, EA}`, dengan N = jumlah ruangan (3–6 untuk rumah uji).
- State `S` (tersembunyi): suhu tiap zona dan massa termal, posisi dan aktivitas penghuni, status perangkat, cuaca, dan harga.
- Observasi `o_i`: sensor lokal (dengan noise), **slice Home Field Map** (zona sendiri dan tetangga), pesan masuk, sinyal harga, serta embedding preferensi.
- Langkah waktu: **Δt = 1 menit** untuk simulasi. Keputusan RA diambil setiap 1 menit **atau** saat ada event (presence berubah, override). Ini model hybrid time/event-triggered.

### 2.2 Observasi Room Agent (contoh, ~40–60 dim)

```text
time:        sin/cos(hour), sin/cos(day_of_week), is_weekend
local:       temp, rh, lux_total, lux_daylight_est, presence_p, n_est, activity_probs[K]
devices:     lamp_bri, lamp_cct, curtain_pos, ac_on, ac_setpoint, fan_on, minutes_since_last_switch
map:         occupancy_p & next_zone_p tetangga (padded ke max_neighbors), comfort_debt tetangga
exogenous:   outdoor_temp, solar_irradiance (forecast 1 jam), shadow_price, tariff
preference:  target_temp_offset, target_lux_by_activity (dari M8)
messages:    m_j untuk j ∈ neighbors (E5, dim kecil, mis. 8 float16)
mask:        action mask dari shield (aksi ilegal = 0)
```

### 2.3 Ruang aksi (multi-diskrit, dengan masking)

| Perangkat | Aksi |
|---|---|
| Lampu | brightness ∈ {0, 10, 25, 50, 75, 100}% × CCT ∈ {2700K, 4000K, 6000K} |
| Gorden | posisi ∈ {0, 25, 50, 75, 100}% |
| AC | {off, on} × setpoint ∈ {22..28 °C} × fan ∈ {auto, low, high} |
| Kipas/plug | {off, on} |
| *No-op* | selalu tersedia (penting untuk menghindari switching berlebih) |

Representasi: satu head kategori per perangkat (factored policy), dengan masking aksi dari shield dan capability perangkat. Perangkat yang tidak ada di ruangan dimasking.

### 2.4 Reward

Reward per agen merupakan kombinasi **lokal** dan **tim**:

```text
r_i = − w_th · thermal_discomfort_i        # degree-minutes di luar [T_pref ± band] saat okupansi
      − w_vis · visual_discomfort_i        # |log(lux / lux_target(activity))| saat okupansi
      − w_e  · energy_i · price_t          # kWh × harga (atau shadow price)
      − w_sw · n_switches_i                # anti-flicker, lindungi kompresor
      − w_ov · override_i                  # penghuni mengoreksi aksi agen (sinyal paling mahal)
      + w_ant · anticipation_bonus_i       # zona sudah nyaman saat penghuni tiba
r_team = − w_peak · max(0, P_total − P_cap) − w_sec · missed_anomaly
R_i = α · r_i + (1 − α) · mean_j(r_j) + r_team
```

- `α` (individualisme vs kooperasi) adalah hyperparameter yang di-sweep di E3.
- Bobot `w` dapat dikondisikan (**preference-conditioned policy**): vektor bobot masuk sebagai input policy. Satu policy bisa berpindah mode "hemat" atau "nyaman" tanpa retrain, dan LLM goal translator cukup mengubah vektor ini.
- **Constraint (CMDP):** `E[thermal_violation] ≤ ε_th`, ditangani dengan Lagrangian PPO (λ dipelajari). Ini lebih stabil daripada men-tuning w_th secara manual.

### 2.5 Algoritma

> **Diperbarui:** portofolio lengkap (Sable, MAT, HAPPO/HASAC, PQN, MARIE, FQL, MACPO, PLR) beserta hyperparameter ada di [14 — Algoritma RL](14-rl-algorithms.md). Spesifikasi konkret observasi, aksi, dan reward ada di [15](15-simulation-spec.md) §6–7. Tabel di bawah adalah ringkasan awal.

| Peran | Algoritma | Catatan |
|---|---|---|
| **Utama** | **MAPPO** dengan parameter sharing + one-hot/embedding ruangan, centralized critic (state global di sim) | Stabil, sederhana, kuat di literatur |
| Pembanding | IPPO (independent), QMIX (aksi diflatten per perangkat), single-agent PPO terpusat | Lihat E1–E2 |
| Komunikasi | MAPPO + **TarMAC-lite** (pesan 8-dim, attention ke tetangga, regularisasi L1 pada pesan untuk menghemat byte) | E5 |
| Arsitektur policy | MLP (baseline) → **GNN** (GATv2) di atas home graph agar invariant terhadap jumlah dan susunan ruangan | E14 |
| Memori | GRU 64 unit (observabilitas parsial) | Hidden state ikut direplikasi untuk failover |
| Offline / sim-to-real | **IQL** atau **CQL** dari log nyata, inisialisasi dari policy sim | E12 |
| Hierarkis (opsional) | High-level "mode" (sleep/away/work/relax/cook) dipilih tiap 15 menit; low-level RA kondisional pada mode | E6 |

Pengaturan training utama: rollout vektor 64–256 rumah paralel (numpy/JAX), episode 1–7 hari simulasi, γ = 0.99 pada Δt = 1 menit (horison efektif sekitar 100 menit; pertimbangkan γ = 0.995 untuk pre-cooling).

### 2.6 Koordinasi energi berbasis harga (Energy Agent)
- EA mempublikasikan **shadow price** `π_t` yang naik ketika prediksi beban total mendekati `P_cap` atau tarif tinggi.
- RA memasukkan `π_t` ke reward dan observasinya, sehingga RA "membeli" energi untuk komfort. Ini koordinasi gaya pasar: desentral, interpretable, dan skalabel.
- Baseline EA: aturan (π = tarif) dan MPC sederhana. Varian RL: PPO yang mengoptimasi π untuk meminimalkan peak + biaya.

## 3. Federated & decentralized learning untuk persepsi

### 3.1 Setting
- **Klien:** setiap sensor node atau ruangan. Datanya **non-IID** karena dapur didominasi "cooking" dan kamar didominasi "sleeping".
- **Model:** activity recognition (M2) dan anomaly AE (M9).
- **Label:** jarang. Sumbernya adalah (a) label lemah dari aturan dan konteks (jam + ruangan), (b) konfirmasi pengguna lewat panel atau speaker ("sedang masak?"), dan (c) pretraining dari CASAS/ARAS.

### 3.2 Pipeline

```mermaid
flowchart LR
  P[Pretrain encoder<br/>CASAS/ARAS, contrastive] --> T[Teacher model di Pi<br/>~1–5M param]
  T -->|gossip FedAvg/FedProx antar Pi| T
  T -->|distilasi pada data publik<br/>+ unlabeled lokal| S[Student int8<br/>ESP32 ≤150KB]
  S -->|fine-tune last-layer<br/>on-device| S
  S -->|logit/embedding ringkas| T
```

- **Antar compute peer:** **gossip learning** (push-pull, tetangga acak tiap ronde, merge = rata-rata berbobot jumlah sampel). Pembanding: FedAvg dengan server dan FedProx.
- **Antar tier (ESP32 ↔ Pi):** **FedDF-style ensemble distillation**. Pi mengumpulkan logit student pada set proxy (data publik + unlabeled lokal), lalu mendistilasi ke teacher, dan sebaliknya teacher mendistilasi ke student baru.
- **On-device di ESP32:** hanya **last layer** (atau bias + last layer, mirip sparse update) yang di-update di RAM, dengan checkpoint ke flash ≤ 1×/jam.
- **Split learning (opsional, E13b):** ESP32 menjalankan 1–2 layer awal, lalu aktivasi dikirim ke Pi. Ukur trade-off bandwidth vs privasi vs akurasi.

### 3.3 Privasi
- Tidak ada data mentah yang meninggalkan node. Yang dipertukarkan hanya bobot, delta, atau logit.
- Opsional: DP-SGD (ε yang wajar) pada update gossip. Laporkan trade-off akurasi vs ε.
- Secure aggregation **tidak** di-scope (rumah tunggal, threat model internal rendah). Fitur ini disebut sebagai future work.

## 4. Adaptasi preferensi (M8)

- **Override = feedback negatif terhadap aksi** sekaligus feedback positif terhadap nilai baru yang dipilih penghuni.
- Model preferensi per penghuni/zona: `T_pref(context) = θᵀ·φ(context)` dengan prior Gaussian, diperbarui Bayesian setiap override (**Thompson sampling**). Konteks meliputi jam, aktivitas, suhu luar, dan identitas jika diketahui.
- Output M8 masuk ke observasi RA (`target_temp_offset`, `target_lux`). RA tidak perlu di-retrain untuk mengikuti preferensi baru.
- Simulator memiliki **user model tersembunyi** (preferensi acak per penghuni + toleransi + probabilitas override), sehingga kecepatan adaptasi bisa diukur (E10).

## 5. Safety shield (M10)

Dua lapis:
1. **Hard shield (deterministik, sebelum aktuasi):**
   - AC: min-on 5 menit, min-off 3 menit, setpoint ∈ [22, 28] °C, maks. 1 perubahan per 2 menit.
   - Lampu: jika `presence_p > 0.7` dan malam hari, brightness tidak boleh 0 kecuali mode tidur atau perintah eksplisit.
   - Gorden: maks. 1 gerakan per 5 menit; tidak bergerak saat mode tidur kecuali dijadwalkan.
   - Override manual penghuni **selalu menang** selama `hold_time` (misalnya 30 menit).
   - Batas daya total: tolak aksi yang membuat `P_total > P_hard_cap` (proteksi MCB).
2. **Soft constraint (CMDP Lagrangian)** di training: comfort violation dan frekuensi switching.

Semua aksi yang dimodifikasi shield dicatat (`shield_interventions`). Metrik ini wajib dilaporkan karena policy yang baik jarang memicu shield.

## 6. LLM goal translator (opsional, Fase 6)

- Model kecil terkuantisasi (misalnya kelas 1–3B, Q4) via llama.cpp/Ollama di Pi 5, atau via NPU jika didukung.
- Output dibatasi **JSON schema** (grammar-constrained decoding):
  ```json
  {"mode": "sleep", "zones": ["bedroom"], "constraints": {"lux_max": 5, "temp": [25.5, 26.5]},
   "weights": {"energy": 0.3, "comfort": 0.7}, "duration_min": 480}
  ```
- Hasilnya divalidasi oleh shield (constraint yang tidak masuk akal ditolak). Policy yang preference-conditioned langsung memakai vektor bobotnya.
- Evaluasi: akurasi parsing pada ~200 perintah uji (Bahasa Indonesia dan Inggris), latensi end-to-end.

## 7. Hal yang sengaja **tidak** dipakai di inti
- **Deep RL langsung di rumah nyata tanpa simulasi.** Terlalu lambat dan terlalu mengganggu penghuni.
- **Kamera.** Masalah privasi; scope persepsi cukup dengan sensor ambient.
- **Model besar di ESP32.** Hanya student int8 yang sangat kecil.
