# 04 — Rencana Simulasi (HomeSwarm-Sim)

## 1. Tujuan simulator

1. Melatih MARL ribuan kali lebih cepat daripada waktu nyata, tanpa mengganggu penghuni.
2. Menyediakan **ground truth** yang tidak tersedia di dunia nyata, seperti posisi penghuni, preferensi tersembunyi, dan state termal penuh. Ini dibutuhkan untuk centralized critic dan evaluasi.
3. Menyuntikkan **kegagalan sistem terdistribusi** (node crash, packet loss, sensor drift) secara terkontrol dan dapat diulang.
4. Menghasilkan **rumah prosedural** untuk generalisasi.
5. Menjadi **digital twin** rumah nyata setelah dikalibrasi (real → sim → real).

## 2. Tingkat fidelitas

| Level | Nama | Isi | Kecepatan target | Dipakai untuk |
|---|---|---|---|---|
| **L0** | GridHome | Grid-world ruangan, okupansi Markov sederhana, termal 1R1C, tanpa jaringan | > 10⁶ step/detik (JAX/numpy vektor) | Debug algoritma, sanity check, sweep hyperparameter cepat |
| **L1** | HomeSwarm-Sim | Termal multi-zona RC, model cahaya siang, model penghuni dari dataset, profil appliance, sensor noise, **model jaringan & node** | 10⁴–10⁵ step/detik (vektor 256 rumah) | Training dan eksperimen utama |
| **L2** | Co-sim EnergyPlus | Validasi termal satu rumah via Sinergym/EnergyPlus | ~real-time × 100–1000 | Mengecek bahwa model RC L1 tidak "terlalu mudah" |
| **L3** | Hardware-in-the-loop (HIL) | Fisika tetap disimulasikan, tetapi agen berjalan di **Pi asli**, messaging lewat **Zenoh asli**, dan ESP32 memutar ulang sinyal sensor (replay) | Real-time atau dipercepat | Mengukur latensi, memori, failover nyata |
| **L4** | Shadow mode | Rumah nyata. Agen mengusulkan aksi tetapi tidak dieksekusi; usulan dibandingkan dengan aturan/penghuni | Real-time | Sim-to-real gap sebelum kontrol aktif |

Benchmark eksternal paralel: **CityLearn** untuk Energy Agent atau koordinasi antar-rumah (E14b), agar hasil bisa dibandingkan dengan literatur.

## 3. Komponen L1

```mermaid
flowchart TB
  W[Weather & solar<br/>EPW Jakarta/Bandung] --> TH
  HG[House Generator<br/>layout, jendela, orientasi] --> TH & LI & NET
  OCC[Occupant Model<br/>semi-Markov dari CASAS/ARAS<br/>+ hidden preference] --> TH & LI & SEN & USR
  APP[Appliance Model<br/>UK-DALE/REFIT profiles] --> TH & PWR
  TH[Thermal Model<br/>RC multi-zona + AC COP] --> SEN
  LI[Light Model<br/>daylight + lamp lux] --> SEN
  PWR[Power & Tariff] --> SEN
  SEN[Sensor Model<br/>noise, false neg PIR, dropout, drift] --> NET
  NET[Network & Node Model<br/>latency, loss, crash, partisi] --> AG[Agents<br/>PettingZoo ParallelEnv API]
  AG --> SH[Shield] --> ACT[Actuator Model<br/>delay, failure, Tuya quirks] --> TH & LI & PWR
  USR[User Model<br/>override, feedback] --> AG
```

### 3.1 House generator (prosedural)
- Parameter: jumlah zona (3–8), adjacency graph (planar, minimal satu jalur dari pintu masuk), luas zona, orientasi dan luas jendela, kualitas insulasi, kapasitas AC per zona, dan perangkat yang ada di setiap zona.
- Template "rumah tipe" Indonesia untuk realisme: tipe 36, 45, 70, apartemen studio dan 2BR.
- **Rumah uji nyata** dimodelkan sebagai preset tersendiri, lalu dikalibrasi di Fase 5.
- Split: `train` (≈1000 rumah acak), `val` (100), `test-iid` (100), `test-ood` (layout dengan jumlah zona di luar rentang train, iklim berbeda).

### 3.2 Thermal model
- Per zona digunakan **2R2C** (udara + massa bangunan), ditambah coupling konduktif antar-zona yang bertetangga:
  ```text
  C_a dT_a/dt = (T_m − T_a)/R_am + (T_out − T_a)/R_ao + Σ_j (T_j − T_a)/R_aj
                + Q_solar·(1 − shade·curtain) + Q_internal(people, appliances) − Q_ac
  C_m dT_m/dt = (T_a − T_m)/R_am
  ```
- AC: `Q_ac = COP(T_out, T_a) · P_el` dengan COP menurun terhadap T_out, ditambah dehumidifikasi sederhana (RH model) karena relevan di iklim tropis.
- Integrasi: Euler eksplisit dengan sub-step 10 detik (stabil untuk konstanta waktu menit).
- **Validasi L2:** untuk 1 zona dan cuaca yang sama, error RMSE suhu terhadap EnergyPlus ≤ 1 °C dalam 7 hari.

### 3.3 Light model
- `lux_daylight = k_window · GHI(t) · (1 − curtain) · orientation_factor + noise` (GHI dari EPW).
- `lux_lamp = Σ lumen_lamp · brightness / area · utilization_factor`.
- Target lux per aktivitas: membaca/kerja 300–500, masak 300, nonton 50–150, makan 150–200, tidur 0–5, lewat 50–100. Ada juga **target CCT sirkadian** (hangat setelah 20.00).

### 3.4 Occupant model
- **Semi-Markov activity model** per penghuni: aktivitas ∈ {sleep, wake/hygiene, cook, eat, work, relax/tv, leave_home, return, toilet, ...}. Distribusi durasi dan matriks transisi dikondisikan pada jam dan hari, lalu **di-fit dari CASAS/ARAS**.
- Aktivitas dipetakan ke zona per rumah sesuai tipe ruangan.
- Multi-penghuni (1–4) dengan interaksi sederhana, misalnya makan bersama.
- **Persona** (pekerja kantor, WFH, mahasiswa, lansia, keluarga dengan anak) menggeser jadwal. Persona menjadi sumber non-IID antar rumah.
- **Hidden preference** per penghuni: `T_pref ~ N(26, 1.0)`, toleransi band, `lux_pref` multiplier, sensitivitas biaya.

### 3.5 User model (override & feedback)
- Penghuni di zona yang tidak nyaman akan melakukan override dengan probabilitas `p_ov = σ(β · (discomfort − tolerance))`, dengan reaction time ~ Exp(mean 3 menit).
- Override menetapkan nilai yang mendekati preferensi tersembunyi, sehingga sinyal untuk M8 informatif tetapi noisy.
- Feedback verbal ("terlalu terang") muncul dengan probabilitas kecil sebagai sinyal alternatif.
- Ada juga **override "iseng"** (noise) agar model preferensi tidak overfit.

### 3.6 Appliance & power
- Profil on/off dan daya per appliance (kulkas, TV, rice cooker, mesin cuci, water heater, dispenser) disampling dari UK-DALE/REFIT, diskalakan ke kisaran daya rumah Indonesia (misalnya batas 2200–4400 VA).
- Beban **deferrable** (mesin cuci, water heater) dengan deadline.
- Tarif: (a) flat, mirip tarif rumah tangga PLN umum, (b) **TOU sintetis** untuk eksperimen DR, (c) opsional PV + baterai kecil.

### 3.7 Sensor model
- **PIR:** false negative tinggi untuk orang diam (p_detect turun setelah 2 menit tanpa gerak). Ini memotivasi fusi dengan mmWave.
- **mmWave (LD2410-like):** mampu mendeteksi orang diam, tetapi ada false positive dari kipas/tirai bergerak.
- **Suhu/RH:** noise σ = 0.2 °C, bias drift lambat, kuantisasi.
- **Lux:** noise multiplikatif 5%.
- **Mic:** hanya fitur energi atau kelas event yang disimulasikan, tidak ada audio.
- **Failure:** dropout (nilai hilang), stuck-at (nilai beku), dan drift. Ketiganya dijadwalkan oleh fault injector.

### 3.8 Network & node model (sisi "swarm")
- Setiap pesan antar-agen dan update map melewati **delay queue**: latensi ~ LogNormal (median 20 ms, ekor sampai 500 ms), loss rate p_loss ∈ [0, 0.3], dan bandwidth cap per link (byte/step).
- **Node crash/restart:** proses Poisson per compute peer, atau dijadwalkan (skenario "cabut Pi B jam 19.00"). Agen pada node mati akan (a) berhenti (mode terpusat) atau (b) di-failover setelah `t_detect + t_takeover` (mode desentral).
- **Partisi jaringan:** grup peer terisolasi selama T menit.
- **Compute model:** setiap peer punya budget FLOPs/step. Jika policy terlalu berat, aksi tertunda. Angkanya dikalibrasi dari benchmark nyata Pi 4/Pi 5/ESP32 di Fase 4.
- Implementasinya **step-based dengan delay queue**, bukan discrete-event penuh, agar tetap bisa divektorisasi. Granularitas sub-step jaringan adalah 1 detik di dalam step 1 menit (opsional).

### 3.9 Actuator model
- Delay eksekusi Tuya LAN ~ 100–800 ms, probabilitas gagal kecil (perintah hilang, perangkat offline).
- Gorden: kecepatan gerak terbatas (posisi berubah bertahap).
- AC via IR: **tanpa feedback state** (open-loop). Agen hanya "mengira" state AC, sehingga perlu estimasi dari suhu/daya plug. Ini tantangan realistis.

## 4. API

- **PettingZoo `ParallelEnv`** untuk agen MARL, dengan wrapper vektor (`VecHomeEnv`, batch rumah).
- **Gymnasium** single-agent wrapper (centralized baseline).
- Konfigurasi via **Hydra/YAML**:
  ```yaml
  sim:
    level: L1
    dt_s: 60
    episode_days: 7
    house: {generator: procedural, split: train, n_zones: [3, 8]}
    weather: {epw: data/weather/IDN_Jakarta.epw, randomize_offset_c: 1.5}
    occupants: {model: semi_markov_casas, n: [1, 4], personas: [office, wfh, student, elderly]}
    tariff: {type: tou_synthetic}
    faults:
      sensor_dropout_p: 0.01
      node_crash_rate_per_day: 0.2
      packet_loss: 0.05
      partition_events: []
    network: {latency_ms_median: 20, bandwidth_bytes_per_step: 512}
  ```
- **Seeding:** seed global → seed per rumah, per penghuni, dan per fault (reproducible).
- **Info dict** per step berisi semua ground truth untuk logging dan centralized critic.

## 5. Validasi simulator (wajib sebelum eksperimen)

| Tes | Kriteria |
|---|---|
| Keseimbangan energi | Energi listrik AC + gain = perubahan entalpi + loss (error < 1%) |
| Free-floating | Tanpa AC, suhu dalam mengikuti suhu luar dengan lag dan redaman yang masuk akal |
| Vs EnergyPlus (L2) | RMSE suhu ≤ 1 °C, 7 hari, 1 zona |
| Statistik okupansi | Distribusi durasi dan jam aktivitas hasil simulasi vs dataset sumber: KS-test tidak menolak pada α = 0.01 untuk aktivitas utama |
| Rule-based baseline | Hasil masuk akal: hampir 0 visual discomfort, energi tinggi |
| Determinisme | Seed sama → trajektori identik (bit-exact di CPU) |
| Kecepatan | L1 ≥ 10⁴ step-agen/detik di laptop |

## 6. Kalibrasi ke rumah nyata (real → sim)

1. Kumpulkan 2–4 minggu log pasif (Fase 5a): suhu/RH per ruang, status AC (plug power), gorden, lampu, presence, dan cuaca lokal (API cuaca atau sensor luar).
2. **System identification:** fit parameter RC per zona (least squares / Bayesian, misalnya `scipy.optimize` atau PyMC), lalu tambahkan residual NN kecil jika error > 0.5 °C.
3. **Occupant model:** fit ulang semi-Markov dari event presence dan aktivitas di rumah nyata (dengan prior dari CASAS).
4. **Domain randomization** di sekitar parameter hasil fit (±20%) untuk fine-tuning policy.
5. Evaluasi gap: bandingkan prediksi sim dan observasi pada 1 minggu holdout.

## 7. Skenario uji standar (scenario suite)

Skenario ini dipakai untuk **gate deployment** dan laporan:

| ID | Skenario | Yang diuji |
|---|---|---|
| SC-01 | Hari kerja normal, 2 penghuni | Kinerja dasar |
| SC-02 | WFH seharian | Komfort jangka panjang, energi |
| SC-03 | Gelombang panas (+3 °C) | Pre-cooling, peak |
| SC-04 | Pulang mendadak lebih awal | Antisipasi vs reaktivitas |
| SC-05 | Peer B mati jam 19.00–21.00 | Failover |
| SC-06 | Partisi jaringan 30 menit | Konsistensi CRDT, policy lokal |
| SC-07 | PIR kamar stuck-at-0 | Fusi sensor, anomaly |
| SC-08 | Tamu (+3 orang, ruang tamu) | Out-of-distribution occupancy |
| SC-09 | Penghuni baru dengan preferensi ekstrem | Adaptasi preferensi |
| SC-10 | Pintu terbuka saat rumah kosong | Deteksi anomali/keamanan |
| SC-11 | Tarif puncak + beban deferrable | Koordinasi energi |
| SC-12 | Mode tidur dari perintah suara | Goal translator + shield |
