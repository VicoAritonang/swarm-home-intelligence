# 20 — TowerSwarm: dari Rumah ke Gedung Apartemen

> *"Satu rumah adalah satu sarang. Satu gedung apartemen adalah satu koloni: ratusan sarang, lorong, lobi, lift, pompa, dan atap yang harus hidup bersama tanpa satu otak pusat yang rapuh."*

Dokumen ini memperluas HomeSwarm (docs/00–18) ke skala **gedung apartemen bertingkat**. Ide intinya tetap sama: ML terdesentralisasi, stigmergi lewat peta bersama, dan federated learning. Bedanya, lingkungannya kini memiliki **ratusan agen heterogen**, **area publik** milik bersama, dan **pemangku kepentingan** dengan kepentingan berbeda: pengelola gedung, penghuni, teknisi, dan PLN.

## 1. Mengapa gedung, bukan hanya rumah

| Aspek | Rumah (HomeSwarm) | Gedung apartemen (TowerSwarm) |
|---|---|---|
| Agen | 4–6 zona | ±100–160 agen: 55 zona publik, unit yang ikut program fleksibilitas, 1 agen plant |
| Siapa yang membayar listrik | Penghuni | Pengelola (tarif B-3 TM ber-WBP) untuk area bersama; penghuni (bulk metering atau meter sendiri) |
| Beban terbesar | AC kamar | AC lobi/koridor 24 jam, lampu basement 24 jam, pompa air, lift, EV, AC unit |
| Kepuasan | 1–4 orang | Ratusan penghuni + tamu + kurir + peserta acara |
| Operasional | Hampir tidak ada | Teknisi, keluhan, kerusakan AC/lampu/pompa, jadwal kolam, booking aula |
| Dampak sistem | Puluhan ribu rupiah/bulan | Puluhan–ratusan juta rupiah/bulan per gedung; skala kota → MW beban puncak yang bisa digeser |

Area publik sering menjadi **beban "tanpa pemilik"**: lampu dan AC koridor menyala 24 jam karena tidak ada yang bertanggung jawab mematikannya. Karena itu gedung adalah tempat yang paling alami untuk sistem kolektif.

## 2. Tujuan (tiga sumbu nilai)

1. **Penghematan biaya.** Tagihan listrik (TOU WBP/LWBP), puncak beban terhadap daya kontrak, PV atap tanpa ekspor (Permen ESDM 2/2024 → harus dikonsumsi sendiri), baterai, dan pemindahan pemompaan air serta pengisian EV ke luar WBP.
2. **Kepuasan penghuni.** Kenyamanan termal diukur dengan **model yang dilatih dari 109 ribu vote nyata** (ASHRAE Global Thermal Comfort DB II), bukan pita suhu buatan. Ditambah kualitas udara (CO₂), pencahayaan memadai (SNI 6197), waktu tunggu lift, EV yang terisi saat berangkat, dan program fleksibilitas yang tidak memaksa (penghuni selalu bisa override).
3. **Kemudahan operasional.** Deteksi dan diagnosis kerusakan otomatis (FDD) yang langsung menjadi **work order**, kalibrasi alarm agar tidak "teriak serigala", forecast keramaian untuk staf, ketahanan saat node komputasi mati (fallback lokal), serta kendali yang bisa diaudit (setiap aksi lewat safety shield).

Ketiga tujuan disatukan dalam satu **objektif termoneter**: rupiah per hari = tagihan energi + harga eksplisit untuk setiap jam-orang tidak nyaman, jam-orang CO₂ tinggi, override, menit menunggu lift, kWh EV yang tidak terpenuhi, dan seterusnya (docs/22 §5). Harga-harga ini adalah **asumsi yang dinyatakan terbuka**, sehingga bisa dinegosiasikan dengan pengelola atau PPPSRS. KPI fisiknya selalu dilaporkan terpisah supaya tidak ada yang tersembunyi di balik satu angka.

## 3. Ide-ide "liar" — mana yang dibangun, mana yang diusulkan

| # | Ide | Status |
|---|---|---|
| W1 | **Swarm ratusan agen dengan satu policy bersama** (MF-MAPPO): lobi, koridor tiap lantai, basement, unit, dan plant memakai satu jaringan saraf. Heterogenitas datang dari one-hot tipe agen dan masker aksi. | ✅ dibangun & dilatih |
| W2 | **Critic mean-field**: critic melihat agregat gedung, bukan konkatenasi 256 agen, sehingga MARL tetap jalan di CPU laptop. | ✅ |
| W3 | **Kenyamanan dari data dunia nyata**: ComfortNet (ASHRAE DB II) menjadi model penghuni di simulator *dan* menjadi fungsi reward. Personalisasi = prior populasi + offset preferensi tiap penghuni. | ✅ |
| W4 | **Federated comfort**: 276 gedung di database sebagai klien FL; vote tidak pernah keluar gedung. Hasilnya mengalahkan model lokal dan PMV/PPD standar. | ✅ (ET1) |
| W5 | **Program fleksibilitas penghuni (opt-in)**: agen unit boleh mematikan AC yang tertinggal di unit kosong, pre-cool sebelum WBP, atau relaks +1 °C, tapi penghuni bisa override kapan saja dan override tersebut dihukum di reward. | ✅ |
| W6 | **Sinyal "feromon" harga internal**: agen plant menyiarkan level fleksibilitas (0/1/2) ke semua agen; maknanya dipelajari, tidak diprogram. | ✅ (emergent) |
| W7 | **FDD federated → work order otomatis** dengan ambang alarm terkalibrasi; nilai operasional dihitung dalam rupiah (pemborosan yang dihindari). | ✅ (ET3/ET4) |
| W8 | **CrowdCast**: forecast keramaian per zona dengan kalender aula, untuk pre-cooling, staf, dan pre-positioning lift. | ✅ (ET5) |
| W9 | **Parkir lift dinamis** (2/3/4 kabin) dengan model antrean; trade-off energi vs waktu tunggu dipelajari. | ✅ (aksi agen plant) |
| W10 | **Ketahanan desentralisasi**: node edge per kelompok lantai; jika satu node mati, agen di node itu jatuh ke refleks lokal (smart-RBC) tanpa mengganggu lantai lain. | ✅ (skenario crash) |
| W11 | **Neural digital twin + MPC**: twin GNN yang dilatih dari log BMS untuk perencanaan 2–4 jam ke depan, dibandingkan dengan MARL. | ⏳ diusulkan (docs/22 §9) |
| W12 | **LLM Building Copilot**: pengelola bertanya "kenapa tagihan Oktober naik?", lalu jawaban di-grounding ke peta CRDT, KPI, dan work order (llama.cpp lokal, M11). | ⏳ diusulkan |
| W13 | **Pasar fleksibilitas antar-gedung / VPP**: banyak gedung menjadi satu Virtual Power Plant untuk program DR PLN di masa depan. | ⏳ visi |
| W15 | **Hive: swarm spesies perangkat + swarm area + swarm learning** — 9 "otak" per jenis perangkat, pesan 16-d antar-zona lewat peta lossy, dan setiap node edge melatih salinannya sendiri lalu gossip ring + federasi per peran antar-gedung (tanpa server, tanpa critic global) | ✅ dibangun & diuji; training multi-seed lewat Lab ([docs/24](24-tower-swarm.md)) |
| W14 | **Perangkat usulan** (SwarmNode langit-langit, IR-CT AC node, Comfort Button, Chute sensor, Lift-lobby crowd beacon) | 📐 spesifikasi (docs/21 §5) |

## 4. Non-goals

- Tidak mengendalikan peralatan keselamatan jiwa (fire alarm, sprinkler, pressurisasi tangga darurat, lift mode kebakaran). Semuanya tetap di sistem bersertifikat. TowerSwarm hanya **membaca** statusnya dan **menghormatinya** lewat shield.
- Tidak memakai kamera di area hunian; sensor keramaian memakai ToF, thermal resolusi rendah, atau mmWave (docs/21 §6).
- Tidak memaksa penghuni: unit hanya dikendalikan bila **opt-in**, dan override selalu menang.
- Tidak mengklaim angka penghematan nyata sebelum ada pilot. Semua hasil di docs/23 adalah **simulasi** dengan asumsi yang ditulis jelas.

## 5. Pertanyaan riset

- **RQ-T1.** Apakah satu policy bersama dengan critic mean-field bisa mengalahkan controller aturan yang kuat (smart-RBC) di gedung yang **belum pernah dilihat**, pada objektif termoneter?
- **RQ-T2.** Apakah model kenyamanan yang dipelajari dari data lapangan (dan dilatih secara federated) memprediksi ketidakpuasan lebih baik daripada PMV/PPD standar?
- **RQ-T3.** Berapa nilai rupiah dari FDD terkalibrasi dibandingkan pemeliharaan reaktif (menunggu keluhan)?
- **RQ-T4.** Seberapa besar kontribusi tiap tuas (area publik, fleksibilitas unit, plant: BESS/pompa/EV/lift) terhadap penghematan?
- **RQ-T5.** Berapa degradasi saat satu node edge mati atau saat paket peta hilang?

## 6. Jalan menuju gedung nyata

1. **Fase T0 — Simulasi** (dokumen ini): sim, baseline, MARL, model supervised.
2. **Fase T1 — Logging pasif** di satu gedung pilot: sensor area publik + meter, tanpa kendali. Dipakai untuk kalibrasi sim (twin, docs/04 L4) dan melatih ulang CrowdCast/FDD dari data nyata.
3. **Fase T2 — Shadow mode**: policy mengusulkan aksi, BMS tetap mengeksekusi (sudah dibuktikan di sandbox HomeSwarm).
4. **Fase T3 — Kontrol area publik** (lampu basement/koridor dulu karena risiko terendah, lalu AC koridor, ventilasi, plant).
5. **Fase T4 — Program fleksibilitas unit** dengan persetujuan PPPSRS dan skema kredit untuk penghuni.
6. **Fase T5 — Multi-gedung**: FL antar-gedung, VPP.
