# 17 — Catatan Implementasi & Deviasi dari Plan

Dokumen ini mencatat **apa yang benar-benar dibangun** saat plan 00–16 dieksekusi, plus setiap keputusan yang menyimpang dari plan beserta alasannya. Angka hasil ada di [reports/RESULTS.md](../reports/RESULTS.md).

## 1. Lingkungan eksekusi

| Item | Plan | Aktual |
|---|---|---|
| Compute training | 1× GPU ≥ 8 GB (docs/16 §1) | **CPU saja** (16 core, tanpa GPU NVIDIA). JAX CPU. |
| Budget on-policy | 200M agen-step per run | **8M agen-step** per run (E1), sama untuk semua varian. Hasil = regime sampel-rendah. |
| Hardware | Pi 5/Pi 4, ESP32-S3, Tuya | Belum ada → diganti **sandbox Docker** (§3). |
| Python | 3.11+ | 3.12 (uv) |

## 2. Simulator (HomeSwarm-Sim v1.1.0)

- Diimplementasikan langsung di JAX (ADR-008): `reset/step` fungsional, `EnvParams`/`EnvState` sebagai NamedTuple pytree, padding `MAX_ZONES=8`, `MAX_DEV=6`, `MAX_OCC=4`, `MAX_PEERS=3`.
- **Model penghuni di-fit dari CASAS Aruba** (Zenodo 17180309, CC-BY-4.0): 10.416 interval berlabel → transisi per bucket jam (Dirichlet α=0.5) + log-normal durasi; dicampur dengan prior persona (bobot fit: elderly 0.7, wfh 0.5, lainnya 0.25; kolom `away`/`enter_leave` tetap dari prior persona).
- **Cuaca**: ERA5 per jam dari Open-Meteo untuk Jakarta/Surabaya (train 2021–22), Denpasar 2022 (val), Jakarta/Surabaya/Denpasar 2023 (test_iid), Bandung 2023 (test_ood). Generator sintetis tropis sebagai fallback CI.
- Deviasi parameter:
  - `k_daylight` 5–12 (bukan 50–120), karena nilai di plan menghasilkan >10 klux di dalam ruangan.
  - Lux lampu memakai faktor bidang-kerja 2–3, karena 1 lampu 1000 lm di 12 m² hanya ±40 lux rata-rata ruang.
  - Token global obs = 18 dengan menambah RH luar. Plan menulis 18, tetapi komponennya hanya berjumlah 17.
  - Head aksi AC = off + 7 setpoint (fan auto), memakai opsi "head tereduksi" di docs/15 §6.2.
- **Bug yang ditemukan & diperbaiki (v1.1.0)**: user model v1.0.0 membuat penghuni yang tidur dan teman sekamar yang terjaga saling override lampu bolak-balik. Ditemukan saat debugging gate "MAPPO > RBC" (docs/14 §3). Semua hasil diulang di v1.1.0; arsip v1.0.0 ada di `reports/raw/archive_sim1.0.0/`.
- Model jaringan di sim: delivery per step (latensi ≪ 60 s). Sub-step 1 detik (opsional di plan) belum dibuat.
- Belum dibuat: L2 co-sim EnergyPlus, PLR (DR uniform dipakai), profil appliance dari UK-DALE/REFIT (masih profil parametrik; data >6 GB), deferrable load dikendalikan agen RL (masih aturan EA).

## 3. Sandbox perangkat (pengganti hardware, L3 HIL)

| Komponen nyata | Di sandbox | Kesetiaan |
|---|---|---|
| Lampu/gorden/plug/IR Tuya WiFi | 1 container per perangkat, **emulator protokol LAN Tuya 3.3** (TCP 6668, AES-ECB, frame 55AA, CRC, push STATUS, discovery UDP 6667). Dikontrol `tinytuya` asli. | Tinggi untuk v3.3. Protokol 3.4/3.5 (negosiasi session key) tidak diemulasi. |
| Latensi/kegagalan Tuya | U[0.1, 0.8] s, 2% frame CONTROL hilang, jendela offline via `sandbox/dev/<id>/fault` | Sesuai docs/12 §5 |
| AC via IR | IR blaster tanpa state; AC hanya ada di fisika world; 2% frame IR hilang; remote fisik penghuni tidak terlihat runtime | Masalah open-loop nyata (R5) |
| ESP32-S3 node | Container Python menjalankan **kode M1 yang sama** dengan sim; firmware C++ M1 diuji identik (golden vector) | M2-S masih surrogate sim (student terlatih belum di-deploy) |
| Pi peer | Container 256 MB, image runtime tanpa JAX/PyTorch (policy NumPy) | Tidak mengukur performa ARM |
| Rumah + penghuni | World HIL: sim JAX `real_home_v1` real-time ×30, penghuni override lewat "saklar dinding" ke emulator | — |
| Jaringan | Docker bridge; chaos: `docker kill`, `tc netem`, `docker network disconnect` | — |

## 4. Runtime

- Zenoh peer-mode (listen + connect eksplisit, tanpa multicast) untuk peer↔peer. MQTT (Mosquitto) untuk ESP32→peer, sesuai ADR-004.
- CRDT: map LWW-register per `(zona, field, sumber)`. **Fusi dan decay dilakukan saat baca**, sehingga hukum semilattice tetap berlaku. Hypothesis menemukan kasus tie HLC; tie-break deterministik ditambahkan.
- Placement: weighted HRW, failover setelah 3 s deteksi + 2 s takeover. State agen (habit, debt, preferensi, timer shield, belief perangkat) direplikasi lewat CRDT → takeover **hangat**.
- Temuan: HRW berbobot tidak memberi agen apa pun ke peer_b di `real_home_v1` (6 agen), sehingga peer_b menjadi hot-standby dan SC-05 asli (peer_b mati) praktis no-op. SC-05a (peer_a mati) ditambahkan. Bounded-load HRW adalah perbaikan yang masuk akal.
- Split-brain saat partisi: kedua sisi bisa mengklaim agen yang sama. Ini diterima (eventual consistency, perintah idempoten) dan dicatat sebagai keterbatasan.
- **MLOps gate (docs/02 §7)**: registry ed25519 menolak artefak yang tidak bertanda tangan, dirusak, atau dari signer tak dikenal. Policy dengan HomeScore > RBC hanya berjalan dalam **shadow mode** (policy mengusulkan, RBC mengeksekusi, kesepakatan dicatat).
- Telemetri: JSONL per peer + topik Zenoh. InfluxDB/Grafana belum; dashboard FastAPI dipakai sebagai gantinya.

## 5. ML

- MAPPO/IPPO/terpusat ditulis sendiri dalam JAX murni (bukan JaxMARL/Mava), supaya actor bisa direimplementasi 1:1 di NumPy untuk Pi. Fitur checklist docs/16 §5 tercakup, kecuali GRU (policy feed-forward + fitur memori: habit forecast, comfort debt, menit sejak switch/override).
- Varian "central" = controller yang melihat obs semua zona (head per-zona berbagi parameter), sebagai pendekatan PPO single-agent terpusat.
- Belum dibuat: GNN/FiLM, Lagrangian (E4), Sable/MAT/HAPPO/HASAC/PQN (E19, menunggu gate MAPPO > RBC sesuai docs/14 §3), HPO DEHB.
- E7: FedAvg/FedProx/gossip diimplementasi langsung di PyTorch (bukan Flower), agar byte & topologi terukur eksplisit.
- E13: PTQ int8 dengan referensi aritmetika integer (gaya TFLM). Ekspor `.tflite` dan semua pengukuran on-device belum.
- E10: versi orde-rendah (AC melacak setpoint ±0.5 °C, user model sama dengan sim).
- Twin M5: fit 2R2C multi-step pada log level-sensor dari sim (latihan untuk Fase 5a).

## 6. Belum dieksekusi (butuh hardware/rumah/waktu)

Fase 5 (logging pasif, shadow di rumah nyata, kontrol aktif, E12), E13 on-device, E14/E14b (GNN, CityLearn), E15, E16–E23, M3, M4 terlatih, M9 terlatih, M11 LLM. Daftar prioritas berikutnya ada di bagian akhir RESULTS.md.
