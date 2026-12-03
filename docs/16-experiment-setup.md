# 16 — Experiment Setup, Optimization & Evaluation Protocol

Dokumen operasional untuk menjalankan eksperimen di [05](05-experiment-plan.md). Isinya mencakup environment, pembagian data/seed, HPO, optimasi training, evaluasi, statistik, serta setup FL, TinyML, HIL, dan rumah nyata.

## 1. Environment komputasi

| Env | Spesifikasi minimal | Dipakai untuk |
|---|---|---|
| **DEV** | Laptop + WSL2 Ubuntu, Python 3.11, JAX CPU, 16 GB RAM | Unit test, debug L0, run kecil |
| **GPU** | 1× GPU ≥ 8–12 GB (RTX 3060/4070, T4/L4 di Colab/Kaggle/cloud sewa) | Training MARL L1, HPO, persepsi |
| **EDGE** | Pi 5 8GB, Pi 5/Pi 4 4GB, Pi 4/Zero 2W, 3–4× ESP32-S3 | Benchmark, HIL, deployment |
| **HOME** | Rumah uji `real_home_v1` | Shadow & kontrol aktif |

Container: `deploy/docker/train.Dockerfile` (CUDA + JAX + PyTorch), `edge.Dockerfile` (arm64, ONNX Runtime). Pin semua versi di `uv.lock`.

## 2. Metrik evaluasi utama: HomeScore

KPI dinormalisasi terhadap RBC-HA di rumah dan skenario yang sama (lebih kecil = lebih baik, 1.0 = setara RBC):

```text
HomeScore = mean( Cost/Cost_RBC, Energy/Energy_RBC, Peak/Peak_RBC,
                  (TDH+δ)/(TDH_RBC+δ), (VDH+δ)/(VDH_RBC+δ), (Override+δ)/(Override_RBC+δ) )
δ = konstanta kecil agar rasio stabil ketika baseline ≈ 0
```

- Dilaporkan per komponen dan agregat. Agregat lintas rumah memakai **IQM + 95% stratified bootstrap CI** (`rliable`).
- **Multi-objektif:** untuk policy preference-conditioned, sapu 15 vektor bobot (simplex grid) untuk mendapatkan front Pareto (Energy vs TDH vs Override). Laporkan **hypervolume** dengan titik referensi = 1.2 × KPI RBC.
- **Metrik sistem** dan **persepsi** sesuai [05](05-experiment-plan.md) §2.

## 3. Seed, split, dan budget

| Item | Ketentuan |
|---|---|
| Seed tuning (HPO) | {0, 1, 2} pada **val houses** |
| Seed final | {100 … 109} (10 seed) pada **test_iid + test_ood**, **tidak pernah dipakai saat tuning** (praktik Eimer et al. 2023†) |
| Budget on-policy (MAPPO/HAPPO/Sable/MAT/IPPO) | 200M agen-step (≈ 33M step env × 6 agen) |
| Budget off-policy (HASAC) | 20M agen-step (perbandingan juga pada *wall-clock* yang sama) |
| Budget PQN | 200M agen-step |
| Evaluasi berkala | Tiap 5% budget: 32 rumah val × 3 hari, deterministik (argmax) |
| Evaluasi final | 100 rumah × 7 hari × 10 seed per split |

Laporkan dua sumbu: **sample efficiency** (KPI vs agen-step) dan **compute efficiency** (KPI vs GPU-jam).

## 4. Hyperparameter optimization (HPO)

### 4.1 Protokol
1. **Optimizer HPO: DEHB**† (Differential Evolution + Hyperband) dengan multi-fidelity budget `{10M, 40M, 200M}` agen-step. Pada studi Eimer et al.†, DEHB lebih baik daripada random search dan PBT ketika budget besar, dan PBT rentan overfit ke seed tuning.
2. **Budget HPO yang sama per algoritma:** 32 konfigurasi × 10M (1 seed) → 8 × 40M (2 seed) → 2 × 200M (3 seed) ≈ 2.6B agen-step ≈ 13 run penuh-ekuivalen per algoritma. Budget ini sama untuk semua algoritma agar adil. Jika compute terbatas, turunkan proporsional dengan tetap sama untuk semua algoritma.
3. **Objektif HPO:** IQM HomeScore pada val houses (3 seed). **Bukan** return training.
4. **Ruang pencarian:** [14](14-rl-algorithms.md) §5.
5. **Joint shaping-HPO (opsional):** bobot *shaping* (`w_sw`, `w_ant`, α) ikut dioptimasi DEHB bersama hyperparameter, seperti dianjurkan Dierkes et al. 2024†. Bobot **objektif** (komfort vs energi) **tidak** di-tune karena menjadi input preferensi.
6. **Seed tuning ≠ seed test** (§3). Konfigurasi terbaik dibekukan sebelum run final.
7. **Tool:** `dehb` (AutoML.org) atau Optuna (sampler TPE + Hyperband pruner) sebagai fallback. Setiap trial adalah run Hydra yang tercatat di MLflow.

### 4.2 Optimasi lanjutan untuk run final (opsional)
- **PBT/PB2** hanya untuk *fine-tuning schedule* (lr, entropy) pada run final terbaik, dengan validasi di seed baru untuk mendeteksi overfit.

## 5. Optimasi training (checklist implementasi)

- [ ] Observasi dinormalisasi (running stats), statistiknya disimpan di checkpoint dan ONNX metadata.
- [ ] Reward scaling per rumah (running std return).
- [ ] Value normalization (ValueNorm/PopArt).
- [ ] Orthogonal init; LayerNorm di encoder dan critic.
- [ ] Grad clipping; lr linear decay; Adam ε = 1e-5.
- [ ] Action masking diterapkan **sebelum** softmax (logit = −1e9), dan mask tersimpan di buffer untuk perhitungan log-prob yang konsisten.
- [ ] GRU hidden reset di awal episode dan saat agen di-*failover* (dalam sim, untuk merepresentasikan failover dingin vs hangat).
- [ ] Rollout berjalan sepenuhnya di GPU (`lax.scan`), tanpa transfer host per step.
- [ ] Profiling: `jax.profiler`; target utilisasi GPU > 70%.
- [ ] Diagnostik yang dicatat: entropy per head, KL, clip fraction, explained variance, λ Lagrangian, % aksi no-op, shield interventions, grad norm.

## 6. Setup eksperimen federated & gossip (E7, E7b, E16)

| Item | Setting |
|---|---|
| Framework | Flower (simulation engine) untuk FedAvg/FedProx; strategi gossip custom (rujukan GLow†); untuk HIL, Flower client di Pi asli |
| Klien | (a) **per zona** di rumah CASAS (non-IID alami), (b) **per rumah** (cross-home), (c) partisi Dirichlet α ∈ {0.1, 0.5, 1.0} untuk studi sensitivitas |
| Model | M2-T (teacher), M2-S (student), M9-L |
| Ronde | 100 (FedAvg/FedProx); gossip: 100 "epoch gossip" dengan jumlah pertukaran per node yang setara |
| Local epochs | {1, 2, 5}; batch 64; AdamW lr 1e-3 → cosine |
| Partisipasi | 100% (rumah tunggal) dan churn 20% (node offline acak) |
| FedProx μ | {0.001, 0.01, 0.1} |
| Topologi gossip | ring, random k-regular (k = 2), fully connected; push-pull; merge berbobot jumlah sampel |
| Personalisasi | Fine-tune head lokal 1 epoch setelah global (gaya FedRep) atau DPFL† sebagai pembanding lanjutan |
| Kompresi update | fp32 vs int8 (stochastic rounding) vs top-k 10% |
| Metrik | macro-F1 global dan per klien (mean, worst-10%), byte total, ronde sampai F1 target, waktu wall-clock di Pi |
| DP (E16) | DP-SGD lokal, clipping C = 1, noise menurut ε target, akuntansi Opacus/RDP |

## 7. Setup TinyML (E13)

**Pipeline kompresi:**
1. Train float32 (PyTorch), lalu distilasi dari teacher (T = 3, α_KD = 0.7).
2. **QAT** (quantization-aware training) 5–10 epoch, lalu ekspor ke ONNX → TFLite int8 (full-integer, input/output int8). Bandingkan dengan PTQ.
3. Opsional: pruning struktural 30–50% channel, lalu fine-tune.
4. Cek kompatibilitas operator TFLM + ESP-NN dan ukur arena (`MicroInterpreter::arena_used_bytes()`).

**On-device fine-tune (last-layer):**
- Opsi A: implementasi manual SGD untuk layer Dense terakhir (C++, float32 di PSRAM). Fitur dari backbone int8 dibekukan.
- Opsi B: **AIfES**† (mendukung training FNN on-device di Arduino/ESP32), atau impor bobot dari PyTorch.
- Buffer 256 sampel berlabel di PSRAM; update setiap 32 sampel; **checkpoint ke flash maksimal 1×/jam** (ADR-007).

**Pengukuran:**
| Metrik | Cara |
|---|---|
| Latensi | `esp_timer_get_time()`, median dan p99 dari 1000 inferensi |
| RAM | `heap_caps_get_free_size()` sebelum/sesudah + arena TFLM |
| Flash | Ukuran partisi model |
| Energi | INA219/INA226 pada jalur 5V/3V3, integrasi arus × tegangan per inferensi (rata-rata 1000) |
| Write flash/hari | Counter di firmware, lalu dibandingkan dengan spesifikasi endurance flash |
| Akurasi | Inferensi on-device pada set uji yang di-stream via serial; bandingkan dengan float |

## 8. Setup HIL (L3)

```mermaid
flowchart LR
  SIM[Sim server - laptop/GPU<br/>fisika + penghuni real-time ×k] -- "sensor stream (Zenoh)" --> ESP[ESP32 replay mode<br/>menjalankan M1/M2-S nyata]
  SIM -- "sensor stream" --> PEERS[Pi A, B, C<br/>runtime HomeSwarm asli]
  ESP --> PEERS
  PEERS -- "perintah aktuator" --> SIM
  CHAOS[Chaos controller<br/>kill container, tc netem loss/delay, partisi iptables] --> PEERS
```

- Kecepatan: real-time ×1 (latensi) dan ×10 (perilaku jangka panjang; agen dibatasi oleh kemampuan Pi, dan ini sengaja diukur).
- Fault injection nyata: `docker kill`, cabut daya Pi, `tc netem` (delay/loss), `iptables` (partisi).
- Ukur: latensi end-to-end (sensor event → perintah, dengan timestamp HLC), failover_s, konsistensi map setelah partisi (waktu konvergensi), CPU/RAM/suhu SoC.
- Bandingkan hasil kontrol HIL dengan sim murni pada skenario yang sama (validasi model jaringan sim).

## 9. Setup rumah nyata (E12)

| Fase | Durasi | Desain | Kriteria lanjut |
|---|---|---|---|
| Pasif | 2–4 minggu | Logging saja, RBC-HA berjalan | Data cukup untuk kalibrasi M5 (RMSE ≤ 0.7 °C pada holdout) |
| Shadow | 2 minggu | Policy mengusulkan aksi, RBC yang mengeksekusi | Agreement ≥ 80%, 0 pelanggaran shield, prediksi komfort ≥ 0.8 korelasi |
| Aktif bertahap | 1 minggu per tahap | Lampu → + gorden → + AC | Override/hari ≤ baseline RBC |
| Evaluasi A/B | ≥ 4 minggu | **Crossover ABAB per minggu** (RBC vs HomeSwarm), atau per hari bergantian | — |

- **Normalisasi cuaca:** regresi energi harian terhadap *cooling degree-days* (base 24 °C) dan GHI; laporkan penghematan setelah koreksi, beserta CI bootstrap per hari.
- **Stop criteria (rollback otomatis ke RBC):** override/hari > 2× baseline selama 2 hari, TDH harian > 2× baseline, atau keluhan penghuni.
- **Kuesioner singkat** penghuni (skala 1–5 kenyamanan, gangguan) setiap minggu. Ini data kualitatif untuk laporan.

## 10. Registri eksperimen (lengkap, termasuk tambahan baru)

| ID | Judul | Dok | Prioritas |
|---|---|---|---|
| E0 | Baseline suite (RBC-HA, RBC-IFTTT, MPC, Oracle, CHESCA-like) | 05 | MVP |
| E1 | Terpusat vs IPPO vs MAPPO vs QMIX | 05 | MVP |
| E1b | Granularitas agen | 05 | Full |
| E2 | Parameter sharing & GNN | 05 | MVP |
| E3 | α individual vs tim | 05 | Full |
| E4 | Lagrangian vs penalty; + MACPO | 05/14 | Full |
| E5 | Medium koordinasi & bandwidth | 05 | MVP |
| E6 | Hierarkis (mode manager) | 05 | Opt |
| E7 / E7b | Agregasi FL/gossip; distilasi lintas-tier | 05 | MVP / Full |
| E8 | Robustness fault (sim + HIL) | 05 | MVP |
| E9 | Decay rate stigmergi | 05 | Full |
| E10 | Adaptasi preferensi | 05 | MVP |
| E12 | Sim-to-real | 05 | MVP |
| E13 / E13b | TinyML; split learning | 05 | MVP / Opt |
| E14 / E14b | Generalisasi layout; CityLearn | 05 | Full |
| E15 | Learned map fusion | 05 | Full |
| E16 | DP gossip | 05 | Opt |
| E17 | LLM goal translator | 05 | Opt |
| **E18** | **LLM-assisted reward shaping (Eureka-style)**: LLM mengusulkan shaping term, lalu dievaluasi dengan HomeScore tetap; 5 run independen karena variansi tinggi | 14 | Opt |
| **E19** | **SOTA shoot-out**: MAPPO vs HAPPO vs HASAC vs MAT vs Sable vs PQN-VDN (budget dan HPO sama), plus uji Sable di bawah packet loss (eksekusi autoregresif) | 14 | **MVP** |
| **E20** | **Curriculum**: DR uniform vs PLR vs curriculum manual; evaluasi pada test_ood | 15 | Full |
| **E21** | **World model dari data nyata** (MARIE-style / GNN dynamics) vs twin RC vs keduanya (Dyna) untuk fine-tune | 14 | Opt |
| **E22** | **Forecaster shoot-out**: LightGBM vs TTM vs Chronos-Bolt vs seasonal naive (M5b) dan GRU vs GNN-GRU (M4) | 11 | Full |
| **E23** | **Offline fine-tune**: IQL vs FQL dari log shadow, evaluasi di twin terkalibrasi | 14 | Full |

## 11. Ablation matrix (untuk model akhir terbaik)

| Komponen dihapus | Hipotesis dampak |
|---|---|
| Home Field Map (hanya obs lokal) | Anticipation turun, Peak naik |
| Decay pada map | Rentan terhadap sensor stuck (SC-07) |
| Forecast okupansi M4 di obs | Pre-cooling hilang, sehingga TDH saat kedatangan naik |
| FiLM preferensi (bobot tetap) | Hypervolume turun |
| GNN → MLP | test_ood turun drastis |
| Shield | Pelanggaran komfort/switching (hanya di sim!) |
| Lagrangian → penalty tetap | Variansi TDH antar seed naik |
| Fault injection saat training | Δperf_fault lebih besar |
| PLR → DR uniform | Generalisasi turun |

## 12. Analisis statistik

- Perbandingan utama: **probability of improvement** P(X > Y) dan IQM dengan CI (`rliable`), serta **performance profiles**.
- Uji pasangan: Welch t-test / Mann-Whitney U pada skor per seed, dengan koreksi **Holm-Bonferroni** untuk family per eksperimen.
- Effect size: Cohen's d atau Cliff's delta.
- Rumah nyata: bootstrap per hari, regresi dengan kovariat cuaca; hindari klaim signifikansi berlebihan karena n kecil.

## 13. Estimasi compute total (kasar)

| Blok | Run | GPU-jam (perkiraan) |
|---|---|---|
| E0–E5, E8–E9 | ~150 run (termasuk seed) | 40–80 |
| HPO (6 algoritma × ~13 run-ekuivalen; 1 run penuh ≈ 0.3–1 GPU-jam di sim JAX) | ~78 run-ekuivalen | 30–80 |
| E19 final (6 algo × 10 seed) | 60 | 30–60 |
| E14/E20 | ~40 | 20–40 |
| Persepsi + FL (E7, E7b, E16, E22) | ~100 | 10–20 |
| **Total** | | **~130–280 GPU-jam** |

Estimasi ini mengasumsikan sim JAX mencapai target throughput ([15](15-simulation-spec.md) §12). Jika tidak tercapai, kurangi jumlah seed HPO, budget agen-step, atau jumlah algoritma Tier C (prioritaskan MAPPO, HASAC, Sable).

## 14. Reproducibility checklist (per hasil yang dilaporkan)

- [ ] Git commit + `uv.lock` + digest image Docker
- [ ] Config Hydra lengkap (tercatat otomatis)
- [ ] Versi sim + hash parameter rumah dan split
- [ ] Seed list
- [ ] Hash dataset (manifest)
- [ ] Checkpoint final + statistik normalisasi
- [ ] Script plot `reports/figures/make_<eid>.py`
- [ ] Hasil mentah (CSV per seed per rumah) di `reports/raw/<eid>/`
- [ ] Satu perintah reproduksi: `make reproduce EID=e19`
