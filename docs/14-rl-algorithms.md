# 14 — Portofolio Algoritma RL (State of the Art, per Nov 2026)

Tujuannya **bukan** memakai satu algoritma "paling baru" lalu berharap berhasil. Tujuannya membangun **portofolio** yang mencakup:
(a) baseline kuat yang teruji, (b) SOTA terkini yang relevan dengan struktur masalah kita, dan (c) baseline non-RL yang sering diremehkan tetapi terbukti menang di kompetisi energi.

> † = diverifikasi lewat pencarian saat penyusunan. Status "SOTA" cepat berubah. **Lakukan pengecekan ulang literatur (arXiv, Mava/JaxMARL changelog) di awal Fase 2.**

## 1. Struktur masalah → implikasi algoritma

| Sifat masalah HomeSwarm | Implikasi |
|---|---|
| Kooperatif, observasi parsial, 3–8 agen | CTDE (critic terpusat, actor lokal); memori (GRU/retention) |
| **Agen heterogen** (Room Agent ≠ Energy Agent; tiap ruangan punya perangkat berbeda) | Algoritma *heterogeneous-agent* (HAPPO/HASAC), atau parameter sharing + embedding peran + action masking |
| Aksi **multi-diskrit** (per perangkat) | Policy-gradient dengan factored categorical; value-based perlu dekomposisi aksi |
| Horison panjang (pre-cooling 30–60 menit, siklus harian) | γ tinggi (0.99–0.995), GAE, memori panjang (Sable memproses episode panjang) |
| Simulator bisa divektorisasi (JAX) | On-policy masif (MAPPO/Sable) dan **PQN** (tanpa replay buffer) sangat cocok |
| Data nyata terbatas, digital twin tersedia | Model-based / Dyna (world model hanya saat training), offline RL dari log |
| Ada constraint keselamatan/komfort | Safe MARL (Lagrangian/trust-region) + shield keras |
| Multi-objektif (energi vs komfort vs gangguan) | Policy *preference-conditioned* + evaluasi Pareto |
| Layout rumah bervariasi | Policy GNN/entity-based + curriculum procedural (PLR) |

## 2. Portofolio

### Tier A — Baseline non-RL (wajib, sering menang)
| Algoritma | Kenapa | Implementasi |
|---|---|---|
| **RBC-HA** (aturan gaya Home Assistant/IFTTT) | Referensi normalisasi (gaya CityLearn: skor < 1 berarti lebih baik dari RBC) | Sendiri |
| **MPC terpusat** (model M5 + forecast M5b, horizon 2–6 jam, OSQP/cvxpy) | Solusi peringkat 2 CityLearn 2023† (HKUST) memakai MPC data-driven + model-based | Sendiri |
| **Hierarkis (gaya CHESCA)**† | Juara control track CityLearn 2023: optimasi per bangunan lalu koordinator komunitas. Analoginya: optimasi per ruangan lalu koordinator rumah | Sendiri, versi sederhana |
| **Oracle MPC** (model sim sempurna, forecast sempurna) | Upper bound realistis | Sendiri |

> **Pelajaran dari literatur:** pemenang CityLearn 2021† (evolutionary search) dan 2023† (hierarkis/MPC) **bukan** deep MARL murni. Jika MARL kita tidak mengalahkan MPC, itu tetap hasil yang jujur dan berharga. Klaim utama kita sebaiknya juga mencakup **robustness, desentralisasi, dan adaptasi**, bukan hanya skor.

### Tier B — Baseline MARL kuat (fondasi)
| Algoritma | Tahun | Kenapa | Library |
|---|---|---|---|
| **IPPO** | 2020 | Baseline independen; mengukur nilai CTDE | JaxMARL / sendiri |
| **MAPPO** | 2022 | Baseline CTDE terkuat dan paling sederhana; masih dipakai sebagai pembanding di paper 2026 | JaxMARL / sendiri (CleanRL-style) |
| **QMIX** / **VDN** | 2018 | Value decomposition klasik | JaxMARL |
| **Single-agent PPO terpusat** | — | Kontroler terpusat (pembanding RQ2) | Sendiri |

### Tier C — SOTA terbaru (kontender utama)
| Algoritma | Venue | Ide | Kenapa relevan untuk HomeSwarm | Library |
|---|---|---|---|---|
| **Sable**† | ICML 2025 | Sequence model atas agen dengan **retention** (RetNet). Memori linear, mampu memproses seluruh episode sebagai memori, skalabel hingga >1000 agen. Mengungguli baseline di 34/45 tugas dan konsisten di atas MAT | Memori panjang untuk rutinitas harian; koordinasi kuat. Catatan: eksekusinya **autoregresif antar-agen**, jadi butuh komunikasi saat eksekusi. Ini kontras menarik dengan CTDE murni (lihat §4) | **Mava** (JAX, InstaDeep) |
| **MAT**† | NeurIPS 2022 | MARL sebagai sequence modeling (transformer encoder-decoder) | Pembanding wajib untuk Sable | Mava / repo MAT |
| **HAPPO / HASAC**† | JMLR 2024 / ICLR 2024 (spotlight) | Update berurutan antar-agen heterogen dengan jaminan monotonic improvement. HASAC adalah versi maximum-entropy (off-policy, robust) | **Agen kita heterogen** (RA vs EA, perangkat berbeda). HASAC off-policy berarti lebih sample-efficient, penting untuk fine-tune dari data nyata | **HARL** (PyTorch, PKU-MARL) |
| **PQN** (+ VDN)† | ICLR 2025 | Q-learning tanpa replay buffer dan target network; stabil berkat LayerNorm; memakai banyak env paralel; kompetitif dengan QMIX di SMAX dan jauh lebih cepat | Sim kita JAX-vectorized, cocok sekali. Alternatif value-based yang modern | **purejaxql** |
| **MAGPO**† | ICLR 2026 | Guided policy optimization untuk MARL (baseline: Sable, MAT, HAPPO, MAPPO di Mava) | Kandidat eksperimen lanjutan bila waktu cukup; cek ketersediaan kode | (cek) |

### Tier D — Model-based & sample efficiency
| Algoritma | Ide | Peran |
|---|---|---|
| **Digital twin sebagai model (Dyna)** | Model fisik terkalibrasi (M5) dipakai untuk rollout imajiner | Default: ini yang paling dapat dipercaya |
| **MARIE**† (2024) | World model transformer multi-agen; **hanya dipakai saat training**, bisa digabung dengan algoritma model-free apa pun | E21: belajar world model dari log nyata untuk mengurangi gap twin |
| **TD-MPC2**† (ICLR 2024) | World model implisit + MPPI planning; kuat di continuous control | Opsional untuk Energy Agent (aksi kontinu: harga dan baterai) |
| **Graph Dreamer**† (NeurIPS 2025) | DreamerV3 berbasis graf, direncanakan untuk HVAC multi-zona | Referensi desain world model GNN |

### Tier E — Offline & offline-to-online (sim-to-real)
| Algoritma | Ide | Peran |
|---|---|---|
| **IQL** (2021) | Expectile regression; stabil dan sederhana | Baseline offline |
| **FQL — Flow Q-Learning**† (ICML 2025) | Policy satu langkah didistilasi dari flow-matching behavior policy; mengungguli Gaussian dan diffusion policy offline RL; bisa langsung di-fine-tune online | Fine-tune policy dari log shadow mode/nyata (per agen, dengan critic CTDE). Catatan: belum ada mekanisme eksplorasi bawaan, tetapi di dunia nyata kita memang ingin eksplorasi minimal |

### Tier F — Safe RL
| Algoritma | Ide | Peran |
|---|---|---|
| **MAPPO-Lagrangian**† | Constraint lunak, multiplier dipelajari | Default constraint TDH ≤ ε |
| **MACPO**† | Trust-region dengan constraint keras + backtracking | Pembanding; laporan AAMAS 2026† menunjukkan violation lebih rendah tetapi kinerja lebih rendah |
| **Shield keras** | Filter deterministik | Selalu aktif, di semua varian |
| **Graph CBF** (AAMAS 2026)† | Neural graph control barrier function | Opsional riset |

### Tier G — Teknik pendukung (diterapkan lintas algoritma)
| Teknik | Sumber | Penerapan |
|---|---|---|
| **LayerNorm di semua MLP** | Dasar teori PQN† | Stabilitas TD |
| **SimbaV2-style critic** (hyperspherical normalization, residual)† | 2025 | Critic besar tanpa instabilitas |
| **Value normalization / PopArt** | MAPPO | Skala reward berubah antar rumah |
| **Preference-conditioned policy** | MORL (bobot dinamis) | Satu policy untuk banyak trade-off; Pareto front |
| **Prioritized Level Replay (PLR) / curriculum** | Jiang et al. 2021 (UED) | Pilih rumah prosedural yang "paling berguna untuk belajar" (regret tinggi) |
| **Domain randomization** | — | Sekitar posterior M5 |
| **LLM-assisted reward shaping (Eureka-style)**† | Eureka 2023; LEARN-Opt 2025 (variansi tinggi, perlu banyak run) | E18 opsional: LLM mengusulkan *shaping terms*, evaluasi tetap memakai KPI tetap |

## 3. Pipeline yang direkomendasikan

```mermaid
flowchart TB
  A[Tier A baselines<br/>RBC, MPC, Oracle] --> S0[Skor normalisasi]
  B1[IPPO, MAPPO, QMIX<br/>di L0 → L1] --> G1{MAPPO > RBC?}
  G1 -- tidak --> DBG[Debug: reward, obs, sim<br/>JANGAN lanjut ke SOTA]
  G1 -- ya --> C1[Tier C: HAPPO/HASAC, Sable, MAT, PQN-VDN<br/>budget sama, HPO sama]
  C1 --> P[Pilih 1–2 terbaik<br/>+ ablation arsitektur GNN/FiLM]
  P --> SF[Safe variant<br/>Lagrangian vs MACPO + shield]
  SF --> CU[Curriculum PLR + domain randomization<br/>→ generalisasi ood]
  CU --> RT[Real: kalibrasi twin → shadow → FQL/IQL fine-tune → aktif]
```

**Algoritma utama yang direncanakan (hipotesis awal):**
- **Kandidat 1: MAPPO + GNN + Lagrangian.** Paling sederhana, cocok untuk eksekusi terdesentralisasi murni.
- **Kandidat 2: HASAC.** Heterogen dan off-policy, sehingga cocok untuk fine-tune dari data nyata.
- **Kandidat 3: Sable.** SOTA dan memori panjang. Dievaluasi juga dalam "mode komunikasi" karena eksekusinya autoregresif.
- Pemenang ditentukan oleh E19 (lihat [16](16-experiment-setup.md)), bukan oleh asumsi.

## 4. Catatan desentralisasi: eksekusi tiap algoritma

| Algoritma | Eksekusi | Konsekuensi di HomeSwarm |
|---|---|---|
| MAPPO/IPPO/HAPPO/HASAC (actor lokal) | Sepenuhnya lokal | Ideal untuk failover; tidak butuh pesan saat eksekusi (kecuali map) |
| QMIX/VDN/PQN-VDN | Lokal (greedy per agen) | Sama |
| MAT / Sable | **Autoregresif**: aksi agen i bergantung pada aksi agen < i | Butuh 1 putaran pesan per keputusan (urutan agen). Ukur latensi; uji degradasi saat pesan hilang (fallback: agen memakai aksi default/no-op untuk agen yang tidak terdengar). **Pertanyaan riset menarik:** apakah keunggulan Sable bertahan di bawah packet loss? |

## 5. Hyperparameter awal dan ruang pencarian

> Nilai default diambil dari praktik umum dan paper asli. Ruang pencarian dipakai DEHB (lihat [16](16-experiment-setup.md) §4). Semua hyperparameter dicatat di config Hydra.

### MAPPO / IPPO / HAPPO (on-policy)
| Param | Default | Ruang pencarian |
|---|---|---|
| lr actor / critic | 5e-4 / 5e-4 | log-uniform [1e-4, 1e-3] |
| γ | 0.99 | {0.99, 0.995, 0.997} |
| GAE λ | 0.95 | [0.9, 0.98] |
| clip ε | 0.2 | {0.1, 0.2, 0.3} |
| PPO epochs | 5 | {3, 5, 10, 15} |
| minibatches | 2 | {1, 2, 4, 8} |
| rollout length × n_envs | 256 × 256 | {128, 256, 512} × {64, 256, 1024} |
| entropy coef | 0.01 → 0.001 (linear decay) | log-uniform [1e-4, 3e-2] |
| value loss coef | 1.0 | [0.5, 2] |
| max grad norm | 10 (MAPPO) / 0.5 | {0.5, 1, 10} |
| GRU hidden | 64 | {64, 128} |
| GNN layers / dim | 2 / 64 | {1, 2, 3} / {32, 64, 128} |
| value norm | ValueNorm on | on/off (ablation) |
| Lagrangian lr (λ) | 5e-3 | log-uniform [1e-3, 5e-2] |

### HASAC (off-policy, HARL)
| Param | Default | Ruang |
|---|---|---|
| lr | 5e-4 | [1e-4, 1e-3] |
| batch size | 1000 | {256, 1000, 2048} |
| buffer | 1e6 transisi | {3e5, 1e6} |
| τ (Polyak) | 0.005 | {0.005, 0.01} |
| α (entropy) | auto (target entropy per head diskrit) | target ratio [0.3, 0.9] |
| UTD | 1 | {1, 2, 4} |
| n-step | 20 (HARL umum) | {1, 5, 20} |

### Sable / MAT (Mava)
| Param | Default | Ruang |
|---|---|---|
| Mulai dari | default Mava untuk tugas kooperatif | — |
| embed dim / blok / head | 64–128 / 1–3 / 1–4 | sesuai kapasitas |
| retention decay κ (Sable) | default Mava | {0.8, 0.9, 0.95} |
| chunk size (episode panjang) | 1 hari (1440 step) atau rollout | {256, 1440} |
| lr | 3e-4 | [1e-4, 1e-3] |
| PPO epochs / clip | 4 / 0.2 | {2, 4, 8} |

### PQN (+VDN)
| Param | Default | Ruang |
|---|---|---|
| n_envs | 256 | {128, 512, 1024} |
| λ (Q(λ)) | 0.65 | [0.3, 0.9] |
| lr | 2.5e-4 | [1e-4, 1e-3] |
| ε-greedy | 1.0 → 0.05 (linear 10–20% budget) | akhir {0.01, 0.05} |
| LayerNorm | wajib | — |
| aksi | per-perangkat head (branching, gaya BDQ) + VDN antar agen | — |

### FQL / IQL (offline)
| Param | Default | Ruang |
|---|---|---|
| α (BC/distillation weight, FQL) | per paper, mulai 10 | log [1, 300] |
| expectile τ (IQL) | 0.7 | {0.7, 0.8, 0.9} |
| β (AWR temperature, IQL) | 3 | {1, 3, 10} |
| flow steps (behavior model) | 10 | {5, 10} |

## 6. Optimasi training (berlaku umum)

- **Optimizer:** Adam (ε = 1e-5), lr linear decay ke 0 di akhir budget; AdamW untuk model persepsi.
- **Inisialisasi:** orthogonal (gain √2 hidden, 0.01 actor head, 1 critic head).
- **Normalisasi:** running mean/std observasi (dibekukan saat ekspor dan disimpan bersama model); reward scaling per rumah; value normalization.
- **Clipping:** grad-norm clipping; clip log-ratio PPO.
- **Presisi:** fp32 untuk RL (stabilitas); bf16 opsional untuk teacher persepsi.
- **JAX:** `jit` seluruh update + `vmap` rumah + `lax.scan` rollout. Seluruh training loop di GPU (gaya PureJaxRL) untuk throughput maksimal.
- **Checkpointing:** tiap N update + "best by val score". Simpan RNG state untuk resume deterministik.
- **Early stopping:** tidak untuk RL utama (budget tetap demi perbandingan adil); hanya dipakai di HPO multi-fidelity.

## 7. Pustaka & keputusan implementasi (ADR-008)

**Keputusan:** simulator L1 ditulis **langsung di JAX** (fungsional, state sebagai pytree, ukuran rumah dipadding ke `max_zones = 8` + mask). Keputusan ini mengganti usulan "NumPy dulu" di [09](09-roadmap-and-risks.md).

**Alasan:** Sable/MAT (Mava), PQN (purejaxql), dan MAPPO/IPPO/QMIX (JaxMARL) semuanya berbasis JAX dan butuh env JAX agar seluruh loop berjalan di GPU. HARL (HASAC/HAPPO) berbasis PyTorch dan memakai wrapper NumPy (`jax → numpy` via `jax.device_get`), yang lebih lambat tetapi masih memadai untuk off-policy.

| Library | Algoritma | Framework | Catatan |
|---|---|---|---|
| JaxMARL† | IPPO, MAPPO, QMIX, VDN | JAX | Interface mirip PettingZoo/Gymnax |
| Mava† | Sable, MAT, (MAPPO, IPPO) | JAX | Versi Sable yang dirawat |
| purejaxql† | PQN, PQN-VDN | JAX | Kode resmi PQN |
| HARL† | HAPPO, HATRPO, HASAC | PyTorch | Referensi resmi heterogeneous-agent |
| fql (resmi)† | FQL | JAX | Offline / offline-to-online |
| Implementasi sendiri | RBC, MPC, MAPPO-Lagrangian, PLR, wrapper | JAX/NumPy | Porsi orisinal portofolio |

**Strategi:** env mengikuti interface JaxMARL (`reset(key)`, `step(key, state, actions)`), lalu adapter tipis dibuat untuk Mava dan purejaxql. Hindari fork besar; kontribusi env sebagai paket terpisah `homeswarm-sim`.
