# 07 — Software Stack & Struktur Repo

## 1. Stack

| Area | Pilihan | Alasan / catatan |
|---|---|---|
| Bahasa | Python 3.11+ (sim, ML, runtime peer), C++ (firmware ESP32) | — |
| Env API | **Gymnasium**, **PettingZoo** (`ParallelEnv`) | Standar komunitas; kompatibel JaxMARL/MARLlib |
| Sim numerik | **JAX** (fungsional, vmap/scan), wrapper NumPy/PettingZoo untuk library PyTorch | ADR-008: dibutuhkan Mava/JaxMARL/purejaxql |
| RL | **JaxMARL** (IPPO/MAPPO/QMIX), **Mava** (Sable/MAT), **purejaxql** (PQN), **HARL** (HAPPO/HASAC, PyTorch), FQL resmi; implementasi sendiri: RBC, MPC, MAPPO-Lagrangian, PLR | Lihat [14](14-rl-algorithms.md) |
| HPO | **DEHB** (AutoML.org), Optuna sebagai fallback | Lihat [16](16-experiment-setup.md) §4 |
| MPC | cvxpy + OSQP | Baseline Tier A |
| Forecasting | LightGBM, TinyTimeMixer, Chronos-Bolt/Chronos-2 | M5b |
| DL | **PyTorch** (training), **ONNX Runtime** (inferensi di Pi) | ONNX Runtime ringan di ARM64 |
| GNN | PyTorch Geometric (atau implementasi GAT manual yang kecil) | Policy GNN dan map estimator |
| FL / gossip | **Flower** (FedAvg/FedProx baseline + strategi gossip custom, rujukan GLow) | Ada contoh resmi Raspberry Pi |
| Offline RL | Implementasi IQL/CQL sendiri atau d3rlpy | E12 |
| Bandit | Implementasi sendiri (LinUCB, Bayesian linear Thompson) | Kecil dan transparan |
| TinyML | **TensorFlow Lite Micro** + **ESP-NN** (via esp-tflite-micro), konversi PyTorch → ONNX → TFLite int8 | Jalur deploy standar ESP32-S3. Alternatif: Edge Impulse untuk prototyping cepat |
| Firmware | **ESP-IDF** (C++) untuk node TinyML; ESPHome untuk node sederhana | ESP-IDF memberi kontrol memori dan PSRAM yang dibutuhkan fine-tune |
| Messaging | **Eclipse Zenoh** (peer), MQTT (Mosquitto) untuk ESP32/ESPHome, dan bridge zenoh-plugin-mqtt | Lihat ADR-004 |
| CRDT | Implementasi sendiri: LWW-map + HLC + decay | Struktur kecil dan spesifik; library umum seperti Automerge terlalu berat |
| Tuya | **tinytuya** (sinkron), local-tuya (async/MQTT) | Kontrol LAN |
| Integrasi opsional | Home Assistant (UI, perangkat tambahan, voice pipeline) | Bukan dependensi inti |
| LLM (opsional) | llama.cpp / Ollama + grammar JSON | Goal translator |
| Config | **Hydra** + OmegaConf | Sweep eksperimen |
| Tracking | **MLflow** (lokal) atau W&B | — |
| HPO | Optuna | — |
| Telemetry | InfluxDB atau TimescaleDB + **Grafana**; dashboard map dengan FastAPI + WebSocket + frontend ringan | Dashboard Home Field Map untuk demo |
| Packaging | **uv** (atau Poetry), Docker multi-arch (amd64/arm64), docker compose per peer | Reproducible |
| Kualitas | ruff, mypy (strict untuk `core/`), pytest, pre-commit, GitHub Actions (lint + unit test + smoke sim) | — |
| Statistik eval | `rliable`, scipy | IQM, bootstrap CI |

## 2. Struktur repo (rencana)

```text
decentralized-ml/
├── README.md
├── docs/                         # dokumen perencanaan (folder ini)
│   └── adr/                      # ADR lengkap bila diperlukan
├── pyproject.toml
├── configs/                      # Hydra
│   ├── sim/                      # L0, L1, preset rumah, faults
│   ├── agent/                    # mappo, ippo, qmix, ppo_central, rbc
│   ├── fl/                       # fedavg, fedprox, gossip, feddf
│   └── experiment/               # e00_baselines.yaml ... e17_llm.yaml
├── homeswarm/
│   ├── sim/                      # HomeSwarm-Sim
│   │   ├── house_gen.py
│   │   ├── thermal.py
│   │   ├── light.py
│   │   ├── occupants.py
│   │   ├── appliances.py
│   │   ├── sensors.py
│   │   ├── network.py            # delay queue, loss, crash, partisi
│   │   ├── actuators.py
│   │   ├── env.py                # PettingZoo ParallelEnv
│   │   └── scenarios.py          # SC-01..SC-12
│   ├── core/                     # dipakai di sim DAN runtime nyata (kode sama)
│   │   ├── field_map.py          # CRDT + HLC + decay
│   │   ├── shield.py
│   │   ├── obs_builder.py        # observasi identik sim/real
│   │   ├── placement.py          # HRW + failover
│   │   └── schemas.py            # pesan & topik
│   ├── agents/
│   │   ├── rbc.py
│   │   ├── mappo.py
│   │   ├── ippo.py
│   │   ├── qmix.py
│   │   ├── comms.py              # TarMAC-lite
│   │   ├── gnn_policy.py
│   │   ├── energy_agent.py
│   │   └── preference_bandit.py
│   ├── perception/
│   │   ├── datasets/             # loader CASAS, ARAS
│   │   ├── models.py             # teacher, student
│   │   ├── fl/                   # flower strategies: gossip, feddf
│   │   └── export.py             # torch → onnx → tflite int8
│   ├── twin/                     # sysid termal, fit okupan
│   ├── runtime/                  # daemon per peer
│   │   ├── peer.py
│   │   ├── zenoh_bus.py
│   │   ├── tuya_bridge.py
│   │   ├── registry.py           # model registry + signature
│   │   └── telemetry.py
│   ├── llm/                      # goal translator (opsional)
│   └── eval/                     # metrik, rliable, plot
├── firmware/
│   └── sensor-node/              # ESP-IDF project
│       ├── main/
│       │   ├── sensors/          # ld2410, sht31, bh1750, pir, i2s_mic
│       │   ├── ml/               # tflm inference + last-layer trainer
│       │   └── net/              # mqtt/zenoh-pico
│       └── models/               # .tflite hasil export
├── deploy/
│   ├── docker/                   # Dockerfile per role
│   ├── compose/                  # peer-a.yml, peer-b.yml, peer-c.yml
│   └── ansible/                  # provisioning Pi (opsional)
├── dashboard/                    # web UI Home Field Map
├── notebooks/                    # eksplorasi (bukan sumber kebenaran)
├── scripts/                      # download dataset, benchmark, HIL runner
├── tests/
│   ├── sim/                      # energy balance, determinism
│   ├── core/                     # CRDT merge properties (hypothesis)
│   └── agents/
└── reports/                      # hasil eksperimen, laporan akhir
```

**Prinsip penting:** `homeswarm/core/` dipakai **identik** di simulator dan di runtime nyata, termasuk obs builder, shield, dan CRDT. Ini cara paling efektif memperkecil sim-to-real gap di sisi software.

## 3. Konvensi

- **Satuan SI di semua tempat** (°C, W, Wh, lux, detik). Nama variabel diberi akhiran satuan (`temp_c`, `power_w`, `dt_s`).
- Semua angka acak berasal dari `np.random.Generator` yang di-pass eksplisit (tanpa global seed).
- Tes **property-based** (Hypothesis) untuk CRDT: komutatif, asosiatif, idempoten.
- Setiap eksperimen = satu file `configs/experiment/eXX_*.yaml` + entri di `reports/`.
- Versi skema pesan (`schemas.py`) disertai nomor versi agar peer dengan versi berbeda bisa saling menolak dengan aman.

## 4. Environment pengembangan

- Laptop Windows: gunakan **WSL2 (Ubuntu)** atau Docker untuk sim dan training (lebih mulus untuk JAX, Zenoh, dan toolchain ESP-IDF).
- Pi: Raspberry Pi OS 64-bit Lite, Docker, chrony (NTP lokal).
- ESP32: ESP-IDF v5.x via VS Code extension.
