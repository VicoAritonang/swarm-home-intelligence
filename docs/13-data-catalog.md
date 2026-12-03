# 13 — Katalog Data (Sumber, Kegunaan, Pipeline)

Melengkapi [08](08-data-plan.md), yang membahas kebijakan, skema telemetri, dan privasi. Dokumen ini adalah **daftar konkret** data yang dibutuhkan setiap model dan simulator, termasuk cara memprosesnya.

> † = ditemukan/diverifikasi lewat pencarian saat penyusunan (Nov 2026). Lisensi **wajib dicek ulang** di halaman sumber sebelum diunduh. Simpan teks lisensi di `data/LICENSES/`.

## 1. Katalog

### 1.1 Aktivitas, okupansi, dan perilaku penghuni

| Dataset | Isi | Dipakai untuk | Akses |
|---|---|---|---|
| **CASAS free-living**† (Aruba, Cairo, Milan, Tulum, dll.) | Event PIR, pintu, dan suhu dengan label aktivitas; longitudinal | Pretrain/fine-tune M2-T, fit model okupan sim, M4 | Zenodo: https://zenodo.org/records/17180309 (dan rilis raw https://zenodo.org/records/16343844) |
| **CASAS scripted multi-resident**† | Pasangan penghuni melakukan ADL paralel/kolaboratif | Model multi-penghuni, evaluasi M2 multi-orang | https://www.sandia.gov/raiice/?p=6335 |
| **ARAS**† | 2 rumah, multi-penghuni, 2 bulan, 27 aktivitas | Transfer lintas-dataset M2, validasi sim | Situs lab Boğaziçi (cari "ARAS dataset") |
| **Kyoto7 / CASAS lainnya** | Dipakai di benchmark layout-robust 2025 | Uji generalisasi layout M2-T | Situs CASAS |
| **ecobee Donate Your Data (1.000 rumah, 2017)**† | Thermostat 5 menit: setpoint, suhu dalam, RH, motion, runtime HVAC | Prior preferensi setpoint M8, pola okupansi, validasi termal kualitatif | https://www.osti.gov/biblio/1854924 |
| **SmartSense (SmartThings)**† | Riwayat kontrol perangkat berurutan (4 negara) + rutinitas | **Model perilaku kontrol penghuni** (kapan menyalakan apa) untuk user model sim, baseline "antisipasi aksi" | https://github.com/snudatalab/SmartSense |
| **IFTTT recipes dataset**† (50.067 resep) | Aturan otomasi buatan manusia | Membangun **RBC yang realistis** (baseline "aturan populer") | arXiv 2110.00068 |
| **EdgeWisePersona**† (2025) | Sesi bahasa natural ↔ rutinitas (trigger → aksi) | Evaluasi M11 goal translator | arXiv 2505.11417 |

### 1.2 Energi dan perangkat

| Dataset | Isi | Dipakai untuk | Akses |
|---|---|---|---|
| **UK-DALE**† | 5 rumah, daya per-appliance ~6 detik, agregat | Bank profil appliance sim, M9 (konsumsi abnormal) | https://arxiv.org/abs/1404.0284 |
| **REFIT**† | 20 rumah, ~2 tahun, agregat + 9 appliance @ 8 detik | Variasi profil beban (non-IID), M5b pretrain | https://www.nature.com/articles/sdata2016122 |
| **CityLearn datasets**† | Data bangunan dan beban untuk challenge | Benchmark E14b | https://pypi.org/project/CityLearn/ (dataset bawaan paket) |

### 1.3 Cuaca dan iklim

| Sumber | Isi | Dipakai untuk | Akses |
|---|---|---|---|
| **Open-Meteo Historical (ERA5)**† | Data per jam sejak 1940, resolusi 0.25°: suhu, RH, angin, radiasi matahari. Gratis untuk non-komersial | Cuaca multi-tahun kota-kota Indonesia untuk sim (variasi iklim) | https://open-meteo.com/en/docs/historical-weather-api |
| **Open-Meteo Forecast / Historical Forecast**† | Forecast per jam | Input M5b dan EA di rumah nyata; replay forecast realistis (dengan error) di sim | https://open-meteo.com/en/docs/historical-forecast-api |
| **EPW TMYx** (climate.onebuilding.org) | Tahun meteorologi tipikal (Jakarta, Surabaya, Bandung, Denpasar, dll.) | Input standar sim dan co-sim EnergyPlus (L2) | climate.onebuilding.org → Asia → Indonesia |

### 1.4 Standar komfort

| Sumber | Isi | Dipakai untuk |
|---|---|---|
| **SNI 03-6572-2001**† (rentang suhu efektif tropis) | Sejuk nyaman 20.5–22.8 °C, **nyaman optimal 22.8–25.8 °C**, hangat nyaman 25.8–27.1 °C | Default band komfort dan prior M8 (cek dokumen asli dan status revisinya) |
| **ASHRAE 55** (model adaptif) | Rentang komfort adaptif untuk ruang berventilasi alami | Mode "kipas/natural ventilation" dan analisis sensitivitas |
| **SNI pencahayaan** (SNI 6197 / SNI 03-6575, cek versi) | Rekomendasi lux per fungsi ruang | Target lux per aktivitas |

### 1.5 Audio (opsional, M3)

| Dataset | Isi | Catatan |
|---|---|---|
| **ESC-50** | 2.000 klip suara lingkungan, 50 kelas | Lisensi non-komersial; cocok untuk portofolio |
| **FSD50K** | 51k klip, label AudioSet ontology | Lisensi per klip (CC); filter klip yang sesuai |

### 1.6 Tarif listrik
- **Flat:** tarif rumah tangga PLN sesuai golongan daya (ambil angka terbaru dari pengumuman *tariff adjustment* PLN per kuartal; jangan di-hardcode).
- **TOU sintetis:** dibuat sendiri untuk eksperimen DR, misalnya off-peak 22.00–06.00 = 0.7×, shoulder = 1.0×, peak 17.00–22.00 = 1.6×. Jelaskan di laporan bahwa ini skenario hipotetis.
- **Emisi (opsional):** faktor emisi grid per jam sintetis.

### 1.7 Data yang dihasilkan sendiri

| Data | Sumber | Volume perkiraan | Dipakai untuk |
|---|---|---|---|
| **Sim rollouts** | HomeSwarm-Sim | Tak terbatas; simpan hanya subset evaluasi (Parquet) | Semua model RL, pretrain M1/M4 |
| **Sinyal LD2410 sintetis** | Sim posisi orang → energi per gate (model empiris dari rekaman nyata) | — | Pretrain M1 |
| **Sesi berlabel presence** | Rumah sendiri (tap app) | ~10 jam/zona | M1 |
| **Telemetri pasif** | Rumah sendiri | ~50–150k event/hari; ~5–20 MB/hari (Parquet terkompresi) | M4, M5, M8, M13, kalibrasi |
| **Log shadow mode** | Rumah sendiri | 2 minggu | E12, offline RL |
| **Perintah suara/teks sintetis** | LLM besar + verifikasi manual | 500 perintah | M11 |

## 2. Pipeline data

```mermaid
flowchart LR
  RAW[raw/<br/>unduhan asli + checksum] --> BR[bronze/<br/>parse ke Parquet, skema seragam]
  BR --> SV[silver/<br/>taksonomi HomeSwarm, resampling,<br/>sensor text description]
  SV --> GD[gold/<br/>dataset siap-latih per model<br/>+ split + manifest]
  GD --> TR[Training]
  SV --> FIT[Fitting sim<br/>okupan, appliance, preferensi]
```

- `scripts/data/download_<name>.py`: unduh dan verifikasi SHA256.
- `homeswarm/data/<name>.py`: parser raw → bronze.
- Semua tahap menghasilkan `manifest.json` (hash input, versi kode, jumlah baris).

### 2.1 Pemetaan label aktivitas → taksonomi HomeSwarm (contoh)

| CASAS (Aruba) | ARAS | HomeSwarm |
|---|---|---|
| Sleeping, Bed_to_Toilet* | Sleeping | `sleep` (*toilet malam → `toilet`) |
| Meal_Preparation | Preparing Breakfast/Lunch/Dinner | `cook` |
| Eating | Having Breakfast/Lunch/Dinner | `eat` |
| Work | Studying | `work_study` |
| Relax | Watching TV, Listening Music | `relax_tv` |
| Wash_Dishes | Washing Dishes | `cook` |
| Enter_Home, Leave_Home | Going Out | `enter_leave` / `away` |
| Housekeeping | Cleaning | `idle_other` |
| (tidak ada) | Toileting, Showering | `toilet`, `hygiene` |

Pemetaan lengkap disimpan sebagai `configs/data/label_map.yaml` dan di-review manual.

### 2.2 Deskripsi teks sensor (untuk M2-T layout-agnostic)
Setiap sensor diberi deskripsi standar: `"{tipe} sensor di {ruang} {posisi relatif}"`, contohnya `"motion sensor di dapur dekat kompor"` atau `"door sensor di pintu depan"`. Untuk CASAS, deskripsi dibuat dari denah yang menyertai dataset. Untuk rumah sendiri, deskripsi diambil dari `devices.yaml`.

### 2.3 Fitting simulator dari data
| Komponen sim | Data | Metode | Output |
|---|---|---|---|
| Semi-Markov aktivitas | CASAS + ARAS (silver) | MLE durasi (log-normal/gamma per aktivitas × jam-bucket), transisi Dirichlet-smoothed | `occupant_params/*.npz` per persona |
| Pola kontrol perangkat | SmartSense | Frekuensi aksi per jam/perangkat → prior tindakan penghuni di user model | `user_action_priors.yaml` |
| Profil appliance | UK-DALE + REFIT | Segmentasi siklus (threshold + durasi minimum), clustering profil | `appliance_bank.npz` |
| Preferensi setpoint | ecobee DYD | Distribusi setpoint cooling per jam/okupansi, digeser ke konteks tropis (SNI) | `pref_priors.yaml` |
| Cuaca | ERA5/EPW | Konversi ke step 1 menit (interpolasi + noise) | `weather/*.parquet` |

## 3. Split dan kebocoran

- Split **per rumah atau per penghuni**, bukan per jendela waktu acak, untuk menghindari kebocoran dari autokorelasi.
- Data CASAS rumah X tidak boleh dipakai di train dan test sekaligus.
- Untuk data rumah sendiri: split temporal (minggu 1–3 train, minggu 4 test).
- Sim: seed rumah train ∩ test = ∅ (lihat [15](15-simulation-spec.md) §9).
