# 08 — Rencana Data & Privasi

## 1. Sumber data

| Sumber | Jenis | Dipakai untuk | Lisensi / akses |
|---|---|---|---|
| CASAS (WSU, Zenodo) | Event sensor ambient + label aktivitas | Pretrain M2, fit model okupan | Cek lisensi per rilis di Zenodo |
| ARAS (Boğaziçi) | Sensor ambient biner, multi-penghuni | Validasi lintas-dataset, multi-occupant | Cek situs lab |
| UK-DALE | Daya per-appliance | Profil appliance sim, NILM | CC-BY 4.0 (cek ulang) |
| REFIT | Daya agregat + appliance, 20 rumah | Variasi profil beban | Cek ulang (umumnya CC-BY) |
| ecobee DYD (subset publik OSTI) | Thermostat 5 menit | Prior preferensi setpoint, okupansi | Lihat ketentuan OSTI/OpenEI |
| EPW (climate.onebuilding.org) | Cuaca per jam | Input sim (Jakarta, Bandung, Surabaya) | Bebas pakai (cek atribusi) |
| CityLearn datasets | Data bangunan benchmark | E14b | Ikut lisensi CityLearn |
| **Rumah sendiri** | Telemetri sensor + aktuator + override | Kalibrasi twin, fine-tune, evaluasi nyata | Data milik sendiri; persetujuan semua penghuni |

> **Lakukan sebelum dipakai:** baca lisensi tiap dataset, simpan salinan teks lisensi di `data/LICENSES/`, dan cantumkan sitasi di laporan.

## 2. Pemetaan dataset → simulator

1. **CASAS/ARAS → aktivitas:** samakan label ke taksonomi HomeSwarm (≈10 kelas: sleep, hygiene, toilet, cook, eat, work, relax, leave, enter, other).
2. Ekstrak **durasi** dan **transisi** per jam/hari, lalu fit semi-Markov (dengan smoothing Dirichlet).
3. **Sensor event → fitur jendela:** jendela 60 detik, langkah 15 detik, berisi hitungan event per sensor, waktu sejak event terakhir, dan fitur waktu.
4. **UK-DALE/REFIT → appliance:** segmentasi siklus on/off per appliance menjadi bank profil yang disampling sim, lalu skala ke daya tipikal Indonesia.

## 3. Skema telemetri (rumah nyata)

Format time-series (InfluxDB line protocol / tabel Timescale):

```text
sensor_event   (ts, node_id, zone, kind[pir|mmwave|temp|rh|lux|door|sound], value, quality)
semantic_event (ts, node_id, zone, presence_p, n_est, activity_probs[], anomaly_score, model_ver)
device_state   (ts, device_id, zone, attr, value, source[agent|user|app|unknown])
agent_action   (ts, agent_id, zone, proposed{}, executed{}, shield_rule?, policy_ver, mode[shadow|active])
user_feedback  (ts, zone, kind[override|verbal|panel], payload{}, user_id?)
power          (ts, device_id|main, power_w, energy_wh)
system         (ts, node_id, cpu, ram, soc_temp, role[], placement[])
weather        (ts, outdoor_temp_c, rh, ghi_wm2, source)
```

**Data mentah audio dan radar tidak pernah disimpan.** Yang tercatat hanya fitur atau event hasil inferensi.

## 4. Strategi label (rumah nyata)

- **Label lemah** dari konteks (jam + zona + device, misalnya rice cooker ON di dapur → kemungkinan cook).
- **Active learning ringan:** saat model ragu (entropi tinggi) dan konteksnya aman, speaker atau panel bertanya "Lagi masak?" dengan tombol Ya/Tidak. Ini dibatasi maksimal N pertanyaan per hari agar tidak mengganggu.
- **Diary 1–2 minggu** (opsional) di awal untuk ground truth evaluasi.
- Semua label disimpan **lokal** di peer pemilik zona, dan hanya dipakai lewat FL/gossip.

## 5. Privasi & etika

- **Persetujuan tertulis** (informal tetapi eksplisit) dari semua penghuni sebelum logging. Jelaskan apa yang direkam dan apa yang tidak.
- **Minimisasi data:** sensor ambient saja, tanpa kamera, tanpa audio tersimpan.
- **Lokal:** data tidak keluar rumah. Untuk portofolio, publikasikan hanya **data agregat** atau **data sintetis dari sim**, bukan log mentah rumah. Jika ingin merilis sampel, lakukan de-identifikasi (geser waktu, buang zona sensitif, agregasi ke 15 menit).
- **Retensi:** log mentah 90 hari, setelah itu hanya agregat. Ada tombol "hapus data saya".
- **Kill switch:** mode manual total yang mudah diakses penghuni (saklar fisik / scene).
- Ini proyek rumah tangga, bukan riset terhadap subjek manusia di institusi. Namun jika suatu saat dipublikasikan secara akademik dengan data penghuni lain, konsultasikan kebutuhan ethics review.

## 6. Versi data

- Dataset publik: script download + checksum (`scripts/download_*.py`), tanpa commit file besar.
- Data rumah: snapshot mingguan (Parquet) + manifest hash. Dataset yang dipakai setiap eksperimen dicatat hash-nya.
- Opsional: DVC untuk tracking artefak data dan model.
