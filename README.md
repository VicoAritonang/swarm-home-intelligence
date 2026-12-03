# HomeSwarm — Decentralized Collaborative Intelligence for Smart Homes

> *"Setiap perangkat di rumah adalah satu lebah. Tidak ada ratu yang mengatur semuanya, tetapi koloni tetap mencapai tujuannya."*

**HomeSwarm** adalah proyek portofolio machine learning yang membangun **sistem ML terdesentralisasi untuk smart home**. Perangkat-perangkat rumah (lampu, saklar, gorden, AC, smart speaker, panel, sensor) berkolaborasi dengan beberapa **node AI lokal** (Raspberry Pi / SBC kecil) untuk mencapai tujuan rumah: kenyamanan, efisiensi energi, keamanan, dan antisipasi kebutuhan penghuni. Cara kerjanya meniru koordinasi **drone swarm** yang melakukan pemetaan (*mapping*) bersama.

Status: **Fase 0–4 dieksekusi di simulasi + sandbox Docker** (hardware fisik & rumah nyata belum). Hasil lengkap: [reports/RESULTS.md](reports/RESULTS.md).

---

## 🏢 Ekstensi: TowerSwarm — gedung apartemen (docs/20–23)

HomeSwarm diperbesar ke **gedung apartemen 20 lantai** (200 unit, ±410 penghuni, lobi, koridor & lift lobby tiap lantai, aula, gym, co-working, musholla, kolam, 2 basement parkir + EV, PV atap, BESS, pompa air, 4 lift). Satu **policy swarm (MF-MAPPO)** mengendalikan ±135 agen heterogen sekaligus: zona publik, unit yang ikut program fleksibilitas, dan agen plant. Tujuannya satu objektif termoneter: **biaya listrik + kepuasan penghuni + kemudahan operasional**.

| Komponen | Isi |
|---|---|
| Simulator | TowerSwarm-Sim (JAX), 256 slot zona, langkah 5 menit, ±240k agent-step/s di CPU, gedung prosedural untuk split train/val/test |
| Kenyamanan | **ComfortNet** dilatih dari 109 ribu vote nyata (ASHRAE Global Thermal Comfort DB II); mengalahkan PMV/PPD; versi federated (klien = gedung) |
| RL | MF-MAPPO (critic mean-field) vs IPPO vs **Hive** (swarm spesies perangkat + pesan area + swarm learning per node edge, gossip tanpa server) vs Smart-RBC vs BMS-Schedule |
| Operasional | FDD 1D-CNN dengan alarm terkalibrasi → work order otomatis; nilai rupiah vs pemeliharaan reaktif |
| Forecast | CrowdCast (keramaian zona publik + kalender aula) |
| Perangkat | katalog perangkat nyata (Milesight, Butlr, Aqara, Sensibo, Grundfos, KONE, …) + 7 perangkat usulan |
| Lab web | `.\hs.ps1 lab` → http://localhost:8090 : penampang gedung live, proses learning, kenyamanan, FDD, what-if, **tab Eksperimen ▶ (tombol Start training multi-seed + pasca-proses)** |

Hasil: [reports/TOWER_RESULTS.md](reports/TOWER_RESULTS.md) · Visi: [docs/20](docs/20-tower-vision.md) · Gedung & perangkat: [docs/21](docs/21-tower-building-and-devices.md) · Desain ML: [docs/22](docs/22-tower-ml-design.md) · Ringkasan hasil: [docs/23](docs/23-tower-results.md) · Swarm: [docs/24](docs/24-tower-swarm.md)

## Ide inti dalam 6 poin

1. **Tiga tingkat kecerdasan.** Ada *leaf devices* (Tuya: lampu, plug, gorden, IR blaster) yang tidak punya kemampuan komputasi. Ada *sensor nodes* (ESP32-S3 dengan TinyML) yang menjalankan inferensi dan fine-tuning kecil. Ada *compute nodes* (beberapa Pi/SBC sebagai *peer*) yang menjalankan agen RL dan melakukan training.
2. **Multi-Agent RL (CTDE).** Satu agen per ruangan, ditambah satu agen energi. Training dilakukan secara terpusat di simulasi atau replay, lalu **eksekusi berjalan terdesentralisasi**. Jika satu node mati, ruangan lain tetap berfungsi.
3. **Home Field Map (stigmergi).** Ini adalah peta keadaan rumah yang dibangun bersama: probabilitas okupansi, peta termal, peta cahaya, aktivitas, dan skor anomali. Peta disimpan sebagai **CRDT** yang direplikasi di semua node dan nilainya "menguap" (*decay*) seperti feromon. Konsepnya setara dengan *collaborative mapping* pada swarm drone.
4. **Federated & gossip learning.** Model persepsi (presence/activity) dilatih di setiap ruangan atau node tanpa mengirim data mentah. Agregasi dilakukan peer-to-peer (gossip), bukan lewat satu server. Untuk perangkat dengan arsitektur berbeda dipakai *federated distillation* (ESP32 ≠ Pi).
5. **Hybrid ML.** Sistem menggabungkan supervised (persepsi), self-supervised (representasi sensor), forecasting (okupansi/termal), RL (kontrol), contextual bandit (preferensi pengguna dari *override*), safety shield berbasis aturan, dan opsional LLM lokal untuk menerjemahkan bahasa natural menjadi tujuan/constraint.
6. **Sim → Real yang terukur.** Prosesnya bertahap: simulator *HomeSwarm-Sim* (PettingZoo) dengan rumah yang dibangkitkan secara prosedural, benchmark eksternal (CityLearn), hardware-in-the-loop, *shadow mode*, lalu kontrol nyata.

## Implementasi (apa yang sudah jalan)

| Fase | Isi | Status |
|---|---|---|
| 0 Fondasi | `pyproject` (uv), ruff + mypy strict `core/`, pytest + Hypothesis, pre-commit, GitHub Actions, script unduh data + checksum (CASAS Zenodo, ERA5 Open-Meteo 9 kota-tahun) | ✅ |
| 1 Simulator | HomeSwarm-Sim L1 di **JAX** (2R2C multi-zona + kelembapan, cahaya siang/lampu, penghuni semi-Markov **di-fit dari CASAS Aruba**, user/override model, sensor + fault, model jaringan/HRW/CRDT, shield), PettingZoo-style API, 11 skenario SC-01..SC-11, tes validasi docs/04 §5, ±75k agent-step/s di CPU | ✅ (L2 EnergyPlus belum) |
| 2 MARL | RBC-HA/terjadwal/random (E0), MAPPO / IPPO / PPO terpusat di JAX (E1), HomeScore + IQM/bootstrap CI | ✅ budget CPU (8M step, bukan 200M GPU) |
| 3 Persepsi & FL | Pipeline CASAS → window, FedAvg/FedProx/gossip (+int8, churn) (E7), distilasi teacher→student + int8 PTQ integer-exact (E13 bagian sim), M8 bandit (E10) | ✅ (ESP32 fisik belum) |
| 4 Edge & runtime | Runtime peer (Zenoh P2P, CRDT Home Field Map, HRW failover hangat, shield, registry ed25519 + gate, shadow mode), **sandbox Docker 22 container**: 13 perangkat Tuya teremulasi (protokol LAN 3.3, dikontrol `tinytuya` asli), 3 node ESP32 virtual, 3 peer, world HIL, dashboard; chaos suite | ✅ |
| 5 Rumah nyata | Digital twin sysid (dilatih pada log level-sensor dari sim) | ⏳ butuh hardware |
| 6 Ekstensi | LLM goal translator, CityLearn, hierarkis | ⏳ |

### Hasil utama (detail & CI: [reports/RESULTS.md](reports/RESULTS.md))

- **Sistem terdesentralisasi bekerja nyata:** `docker kill` peer → agen diambil alih **3.9–4.8 s** (hangat, state dari CRDT); partisi 30 s → bergabung kembali 3 s; semua peer mati → node ESP32 masuk fallback lokal L-C.
- **Simulator:** lulus tes validasi docs/04 §5 (kecuali L2 EnergyPlus), ±100k agent-step/s di CPU, model penghuni di-fit dari CASAS.
- **MARL (jujur):** pada budget CPU 8M step, MAPPO/IPPO menghemat energi ±17% tetapi **belum mengalahkan RBC** (HomeScore 1.39–1.59). Kandidat MAPPO 24M + perbaikan shaping mendekati paritas (val 1.05, test 1.14) → gate gagal → di-deploy dalam **shadow mode**, sesuai plan.
- **Federated:** FedAvg +16 poin F1 vs training lokal; gossip tanpa server tertinggal 2.5–4 poin; gossip int8 memakai 4× lebih sedikit byte.
- **TinyML:** student distilasi 13k parameter menyamai teacher; int8 turun 1.6 poin; 14 KB flash.
- **Bug sim ditemukan & diperbaiki** lewat debugging gate MAPPO > RBC (override ping-pong, sim v1.1.0).

### Quickstart

```bash
make setup                 # uv venv + deps (CPU)
make data                  # CASAS + cuaca ERA5 + fit model penghuni
make test                  # 30+ tes: CRDT (Hypothesis), shield, validasi sim, interop Tuya, registry, ...
make bench e0              # throughput + baseline
python scripts/train.py agent=mappo seed=0          # Hydra; agent=ippo|central
bash scripts/sandbox/up.sh --speed 30 --ckpt reports/raw/train/mappo_s0/checkpoint.npz
#   → dashboard http://localhost:8080 (peta CRDT vs ground truth, peer, node, kejadian)
python scripts/sandbox/chaos.py kill peer_a         # failover nyata; `suite` untuk semua fault
make report                # → reports/RESULTS.md
```

### Windows dari git clone (PC rumah: Ryzen 7 5700G + RX 6700 XT, 16 GB)

```powershell
git clone https://github.com/VicoAritonang/swarm-home-intelligence.git C:\swarm-home-intelligence
cd C:\swarm-home-intelligence
.\INSTALL.cmd                    # tanpa offline\: unduh uv + Python 3.12 + paket ter-pin (requirements\win-cpu.lock.txt, torch CPU)
.\hs.ps1 lab                     # http://localhost:8090 → tab "Eksperimen ▶" → preset "Paket mahal", paralel 2 → Start
```

Clone ke path pendek (batas 260 karakter Windows). Tanpa bundle `offline\`, installer hanya memasang VC++ runtime (kalau belum ada), Python, dan paket. WSL/Docker tidak disentuh, karena keduanya hanya dibutuhkan sandbox perangkat; training dan Lab tidak memakainya. Training berjalan di CPU (JAX tidak punya backend GPU AMD di Windows). Satu run hive_dec memakai ±3 GB RAM, sehingga Lab membatasi jumlah training paralel sesuai RAM (16 GB → 2). Waktu dan urutan Paket mahal dijelaskan di [docs/24 §5](docs/24-tower-swarm.md).

### Windows offline (PC tanpa internet)

```powershell
# di PC dengan internet: unduh semuanya ke offline\, lalu zip (tanpa .venv)
powershell -ExecutionPolicy Bypass -File scripts\windows\prepare-offline.ps1
powershell -ExecutionPolicy Bypass -File scripts\windows\pack.ps1
# di PC rumah: ekstrak ke C:\, lalu
C:\decentralized-ml\INSTALL.cmd          # Python, wheel, WSL, Docker Desktop, image sandbox
.\hs.ps1 help                             # padanan Makefile: test, e1, sandbox-up, chaos, llm, ...
```

Detail, isi bundle, dan catatan GPU (RX 6700 XT → hanya LLM via Vulkan; JAX tetap CPU): [docs/18](docs/18-offline-home-setup.md).

### Sandbox perangkat (Docker)

```text
 ┌──────────── jaringan IoT (bridge 172.30.0.0/24) ────────────────────────────────────┐
 │  13× Tuya LAN 3.3 emulator  ←── tinytuya ──  peer_a  peer_b  peer_c  ── Zenoh P2P ──┐ │
 │  (lampu, gorden, IR→AC, plug)                  ▲  CRDT gossip, HRW, shield, policy  │ │
 │        │ back-channel (MQTT sandbox/*)         │ MQTT hs/sense/* (MessagePack)       │ │
 │        ▼                                       │                                     │ │
 │   world (HIL: JAX sim real_home_v1 ×30) ──► node-a/b/c (ESP32 virtual, M1 = kode sim)│ │
 │   dashboard (anggota Zenoh read-only + ground truth)  ◄──────────────────────────────┘ │
 └──────────────────────────────────────────────────────────────────────────────────────┘
```

Kode `homeswarm/core/` (CRDT, HLC, HRW, shield, obs builder, estimator, DP mapping) dipakai **identik**
oleh simulator (JAX) dan runtime (NumPy); firmware M1 C++ diuji terhadap golden vector dari kode yang sama.

## Indeks dokumen

| # | Dokumen | Isi |
|---|---------|-----|
| 00 | [Visi & Tujuan](docs/00-vision-and-goals.md) | Problem statement, tujuan, non-goals, research questions, kriteria sukses |
| 01 | [Tinjauan Literatur](docs/01-literature-review.md) | Riset terkait (FedRL HVAC, MARL energi, TinyML training, gossip/split learning, LLM smart home, safe RL, dataset), beserta gap yang diisi proyek ini |
| 02 | [Arsitektur Sistem](docs/02-system-architecture.md) | Tier perangkat, topologi jaringan, Home Field Map (CRDT), learning loops, MLOps on-prem, ADR |
| 03 | [Pendekatan ML](docs/03-ml-approach.md) | Formulasi Dec-POMDP, obs/action/reward per agen, MARL, FL, TinyML, bandit, shield, LLM goal layer |
| 04 | [Rencana Simulasi](docs/04-simulation-plan.md) | Desain HomeSwarm-Sim, model fisik, model penghuni, model jaringan, tingkat fidelitas L0–L4, validasi |
| 05 | [Rencana Eksperimen](docs/05-experiment-plan.md) | 15 eksperimen (hipotesis, baseline, metrik, kriteria), protokol statistik |
| 06 | [Hardware & BOM](docs/06-hardware-and-bom.md) | Daftar perangkat, alternatif, wiring sensor node, layout rumah uji |
| 07 | [Software Stack & Struktur Repo](docs/07-software-stack-and-repo.md) | Pilihan library, struktur direktori, konvensi |
| 08 | [Rencana Data & Privasi](docs/08-data-plan.md) | Dataset publik, skema telemetri, pengumpulan data, etika dan privasi |
| 09 | [Roadmap & Risiko](docs/09-roadmap-and-risks.md) | Fase, milestone, deliverable portofolio, risiko dan mitigasi |
| 10 | [Glosarium](docs/10-glossary.md) | Istilah-istilah penting |

### Desain detail (spesifikasi implementasi)

| # | Dokumen | Isi |
|---|---------|-----|
| 11 | [Model Zoo](docs/11-model-zoo.md) | Spesifikasi 13 model: input/output, arsitektur, ukuran, data, loss, target deploy, baseline |
| 12 | [Katalog Perangkat](docs/12-device-catalog.md) | Kelas smart device, data point Tuya, penempatan di rumah uji, firmware sensor node, Device Abstraction Layer, mode kegagalan |
| 13 | [Katalog Data](docs/13-data-catalog.md) | Semua dataset (aktivitas, energi, cuaca, komfort, audio, rutinitas), pipeline bronze/silver/gold, fitting simulator |
| 14 | [Algoritma RL](docs/14-rl-algorithms.md) | Portofolio: baseline non-RL, MAPPO, HAPPO/HASAC, MAT, **Sable**, **PQN**, MARIE, **FQL**, safe MARL, PLR; hyperparameter dan ruang pencarian |
| 15 | [Spesifikasi Simulator](docs/15-simulation-spec.md) | Persamaan fisika + parameter, model penghuni, observasi/aksi/reward konkret, fault, seeding, curriculum, target performa |
| 16 | [Setup Eksperimen](docs/16-experiment-setup.md) | HomeScore, seed/split/budget, HPO (DEHB), optimasi training, setup FL/TinyML/HIL/rumah nyata, registri E0–E23, statistik, compute |
| 17 | [Catatan Implementasi](docs/17-implementation-notes.md) | Apa yang benar-benar dibangun dan deviasi dari plan |
| 18 | [Setup Offline PC Rumah](docs/18-offline-home-setup.md) | Bundle offline, installer Windows, `hs.ps1`, pemakaian CPU/GPU di Ryzen 5700G + RX 6700 XT |
| 20 | [TowerSwarm: Visi](docs/20-tower-vision.md) | Dari rumah ke gedung apartemen: nilai, ide liar (dibangun vs diusulkan), RQ, jalan ke pilot |
| 21 | [Gedung & Perangkat](docs/21-tower-building-and-devices.md) | Gedung referensi, zona/agen per lokasi, katalog perangkat nyata + usulan, jaringan, privasi |
| 22 | [Desain ML & Simulator](docs/22-tower-ml-design.md) | TowerSwarm-Sim, obs/aksi/shield, MF-MAPPO, ComfortNet/CrowdCast/FDD, objektif termoneter, registri ET0–ET7 |
| 23 | [Hasil TowerSwarm](docs/23-tower-results.md) | Ringkasan & interpretasi hasil, keterbatasan, langkah berikutnya |
| 24 | [Hive: swarm terdesentralisasi](docs/24-tower-swarm.md) | Swarm spesies + area + swarm learning, tingkat desentralisasi tiap varian, biaya komunikasi, cara menjalankan dari Lab |

## Mengapa ini menarik sebagai portofolio

- Menggabungkan **5 bidang** dalam satu sistem yang koheren: MARL, federated/decentralized learning, TinyML/edge AI, distributed systems, dan IoT.
- Ada **simulator orisinal** dan **benchmark terhadap literatur** (CityLearn). Hasilnya bisa dibandingkan, tidak hanya didemokan.
- Ada **deployment fisik** yang nyata, dengan metrik sistem (latensi, memori, byte komunikasi, ketahanan saat node mati).
- Tiap eksperimen punya hipotesis yang jelas, sehingga laporan akhirnya bisa ditulis seperti paper.
