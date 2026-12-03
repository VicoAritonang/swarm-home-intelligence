# 23 — Hasil TowerSwarm: Ringkasan & Interpretasi

> **Status:** angka di bawah berasal dari run pertama (1 seed MF-MAPPO/IPPO). Arsitektur swarm Hive dan paket multi-seed ([docs/24](24-tower-swarm.md)) dijalankan dari tab **Eksperimen** di Lab. `reports/TOWER_RESULTS.md` dibuat ulang otomatis setelah paket itu selesai, termasuk tabel verdict §11.

Angka lengkap beserta CI ada di [reports/TOWER_RESULTS.md](../reports/TOWER_RESULTS.md), yang dihasilkan otomatis dari `reports/raw/tower/`. Semua hasil adalah **simulasi** (TowerSwarm-Sim 0.1.0). Asumsi harga dan perilaku ada di docs/22 §5 & §7. Visualisasi interaktif: TowerSwarm Lab (`.\hs.ps1 lab` → http://localhost:8090).

## 1. Jawaban atas pertanyaan riset

| RQ | Jawaban singkat |
|---|---|
| **RQ-T1** MF-MAPPO vs smart-RBC di gedung unseen | **Ya.** Total termoneter IQM **0,910 [0,905; 0,915]** relatif smart-RBC (−9,0%), lebih baik di **100%** dari 32 gedung uji × 7 hari. IPPO 0,915 [0,910; 0,920]: critic mean-field sedikit lebih baik, tapi CI-nya bersinggungan. |
| **RQ-T2** Kenyamanan dari data nyata vs PMV | **Ya.** Pada vote uji yang sama: AUC 0,637 vs 0,593, MAE TSV 0,796 vs 0,905. **FedAvg antar-gedung (AUC 0,695) ≥ terpusat (0,660) ≫ lokal (0,513).** |
| **RQ-T3** Nilai rupiah FDD | **Kecil di sim ini.** FDD terkalibrasi mendeteksi 71% kerusakan dengan 0,097 alarm palsu per zona-hari. Namun kerusakan area publik hampir tidak berdampak ekonomi di sim, sehingga titik operasi yang optimal secara nilai hanya membunyikan alarm yang sangat yakin (44% deteksi, 0 alarm palsu, ±Rp 0,4 jt/tahun). |
| **RQ-T4** Atribusi tuas | Dari penghematan Rp 975 rb/hari terhadap smart-RBC: zona publik **Rp 511 rb**, unit Rp 290 rb, plant Rp 123 rb (plant menurunkan puncak 397 → 234 kW). Hampir aditif. |
| **RQ-T5** Ketahanan | Satu node lantai mati 1 hari: **+0,4%**; node core (lobi/basement/plant) mati: **+1,6%**; 30% paket peta hilang: **0%**. Semua di bawah kriteria 5%. |

## 2. Dalam rupiah (gedung uji rata-rata, per bulan)

| | BMS-Schedule (hari ini) | Smart-RBC | **MF-MAPPO** |
|---|---|---|---|
| Tagihan listrik | Rp 154 jt | Rp 108 jt | **Rp 99 jt** |
| Penghematan vs hari ini | – | Rp 46 jt (−30%) | **Rp 55 jt (−36%)** |
| Puncak beban | 344 kW | 366 kW | **206 kW** |
| % jam-orang tidak puas | 18,0% | 17,9% | 18,3% |
| CO₂ > 1000 ppm (jam-orang/hari) | 121 | 50 | **38** |
| Override penghuni / hari | 0 | 67 | **0** |

Sebagian besar penghematan terhadap "hari ini" bisa dicapai dengan aturan yang baik (smart-RBC). RL menambah ±Rp 9 jt/bulan di atasnya dan **memangkas puncak 44%**, yang membuka ruang menurunkan daya kontrak atau menambah charger EV tanpa menaikkan daya.

## 3. Apa yang dipelajari swarm (dan apa yang tidak)

1. **AC area publik hampir dimatikan** (61 kWh/hari vs 390 di smart-RBC dan 769 di BMS). ComfortNet, yang dilatih dari data lapangan, menunjukkan orang di gedung ber-AC beriklim panas paling nyaman di sekitar 27,5 °C dan **kedinginan di 23–24 °C**. Untuk zona yang hanya dilewati (koridor, lift lobby), pendinginan hampir tidak menurunkan ketidakpuasan. Ketidakpuasan area publik naik 15% (108 → 124 jam-orang/hari), tetapi dibayar oleh penghematan yang jauh lebih besar. *Catatan*: vote ASHRAE adalah kondisi tunak (duduk). Persepsi orang yang baru masuk dari luar ke lobi (transien) tidak tercakup, sehingga klaim untuk zona transit harus divalidasi di pilot.
2. **Puncak beban ditekan** lewat koordinasi plant (BESS saat WBP, EV digeser, pompa di luar WBP) dan zona.
3. **Lampu presence + daylight** di lobi berkaca dan basement, dengan defisit cahaya lebih rendah dari RBC (9 vs 11 jam-orang/hari).
4. **Ventilasi lebih cerdas**: CO₂ > 1000 ppm turun 24% dibanding RBC, terutama saat acara di aula.
5. **Agen unit konvergen ke "ikut penghuni"**: tidak ada override, tetapi juga tidak mematikan AC di unit kosong (46 kWh/hari tetap terbuang). Aturan RBC yang merelaks setpoint saat WBP justru rugi menurut harga override yang diasumsikan (Rp 268 rb/hari biaya override). Mode "matikan AC unit kosong" jarang valid (state langka) sehingga kurang tereksplorasi. Ini kandidat perbaikan pertama (curriculum/eksplorasi terarah untuk agen unit).
6. **Peta stigmergi kurang dimanfaatkan**: kehilangan 30% paket peta tidak mengubah hasil, artinya policy hampir tidak bergantung pada fitur tetangga. Itu bagus untuk ketahanan, tetapi juga berarti koordinasi antar-zona lewat peta belum terbukti bernilai.

## 4. Model supervised

- **ComfortNet**: mengalahkan PMV/PPD di gedung yang tidak pernah dilihat. FL antar-gedung justru sedikit lebih baik dari terpusat (regularisasi dari heterogenitas klien) dan jauh lebih baik dari model per-gedung. Vote kenyamanan cukup tetap di gedung masing-masing.
- **CrowdCast**: MAE +30 menit 0,225 orang vs 0,358 (persistence) dan 0,497 (habit). AUC "zona akan terisi" 0,989. FedAvg hampir menyamai terpusat (0,256). Okupansi berasal dari model generatif sim, jadi angka ini adalah *upper bound* yang harus dilatih ulang dengan data pilot.
- **FDD**: drift sensor (95%) dan driver lampu rusak (99%) mudah dideteksi. Filter tersumbat (27%), kebocoran refrigeran (43%), dan damper macet (12%) sulit dideteksi dari telemetri BMS biasa tanpa pengukuran kapasitas. Ini argumen untuk perangkat usulan **IR-CT AC Node** (CT clamp + probe supply-air). FedAvg tertinggal dari terpusat (52% vs 71% deteksi pada alarm palsu yang sama).
- **Pelajaran FDD terbesar**: akurasi jendela (aturan argmax: 99% deteksi) tidak berarti apa-apa bila menghasilkan 4,6 alarm palsu per zona-hari (±240 alarm per hari per gedung). Ambang alarm harus dipilih berdasarkan **nilai ekonomi**.

## 5. Keterbatasan (wajib dibaca sebelum mengutip angka)

- Satu seed per varian MARL (budget CPU, ±70 menit/run); CI berasal dari variasi antar-gedung, bukan antar-seed.
- Okupansi, perilaku AC penghuni, dan kerusakan berasal dari model generatif yang dirancang sendiri. Harga komponen non-energi adalah asumsi terbuka.
- Lift dimodelkan sebagai antrean agregat; satu zona per unit; tidak ada keausan peralatan.
- ComfortNet: subset uji tropis-residensial kecil (±175 vote); zona transit di luar distribusi data.

## 6. Langkah berikutnya (prioritas)

1. Eksplorasi terarah/curriculum untuk agen unit (AC di unit kosong = 46 kWh/hari yang belum diambil).
2. Seed ke-2 dan ke-3 untuk MF-MAPPO/IPPO; ablasi tanpa peta.
3. CrowdCast di dalam loop RL (menggantikan fitur habit).
4. Model keausan peralatan + kenyamanan unit di FDD agar nilai operasionalnya realistis; prototipe IR-CT AC Node.
5. Neural twin + MPC sebagai pembanding MARL (docs/22 §9).
6. Pilot logging pasif di satu gedung (Fase T1) untuk kalibrasi semua model generatif.
