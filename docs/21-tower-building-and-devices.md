# 21 — Gedung Referensi, Zona, dan Katalog Perangkat (TowerSwarm)

Dokumen ini menjelaskan **gedung yang disimulasikan**, **perangkat nyata** yang bisa dipasang di setiap lokasi, dan **perangkat usulan** yang belum ada di pasar tetapi layak dicoba. Semua produk adalah referensi untuk simulasi; tidak ada yang perlu dibeli. Spesifikasi yang dikutip sudah dicek ke datasheet atau halaman vendor (lihat §8). Spesifikasi lain ditulis sebagai "kelas perangkat" dan harus dicek ulang sebelum pengadaan.

## 1. Gedung referensi "Menara Swarm" (Jakarta, fiktif)

Konfigurasi: [`configs/tower/menara_swarm.yaml`](../configs/tower/menara_swarm.yaml). Generator prosedural (`homeswarm/tower/building_gen.py`) membuat variasi dengan 10–20 lantai hunian, 6/8/10 unit per lantai, mix unit, kaca, ukuran plant, populasi, faktor K WBP, kerusakan, dan cuaca. Variasi ini dipakai untuk split train/val/test. **Evaluasi selalu dilakukan pada gedung yang belum pernah dilihat.**

```text
                ┌─────────── ATAP: PV 120 kWp · tangki atas 60 m³ · ruang mesin lift · stasiun cuaca
   L21 ┌─────┐  │  10 unit │ koridor (AC) │ lift lobby │   ← node edge "lantai 18–21"
   ...  │ lift│  │  ...                                   │   (6 node edge untuk 20 lantai hunian)
   L2  │ ×4  │  │  10 unit │ koridor (AC) │ lift lobby │
   L1  │     │  │  aula 250 m² · gym 150 · co-working 180 · kids 70 · musholla 70 · kolam (outdoor) │ ← node "podium"
   GF  │     │  │  lobi 350 m² (kaca W/S, plafon 6 m) · lift lobby GF · kantor pengelola/paket │ ← node "core"
   B1  └─────┘  │  parkir 2 zona × 1.500 m² · 10 charger EV 7.4 kW
   B2           │  parkir 2 zona × 1.500 m² · tangki bawah · pompa transfer 2×11 kW · panel LVMDP
```

| Item | Nilai referensi | Sumber/alasan |
|---|---|---|
| Unit | 200 (studio 24 m² 30%, 1BR 36 m² 35%, 2BR 54 m² 25%, 3BR 80 m² 10%) | tipikal apartemen menengah Jakarta |
| Penghuni | ±410 orang, 5 persona (pekerja kantor, WFH, mahasiswa, lansia, keluarga) | persona HomeSwarm |
| Daya kontrak | 555 kVA (B-3/TM), pf 0,9 → 500 kW | tingkat daya standar PLN |
| Tarif | LWBP Rp 1.035,78/kWh; WBP = K × LWBP, K = 1,5 (generator: 1,4–2,0), WBP 17.00–22.00 | struktur tarif B-3/TM 2026 [S1] |
| PV atap | 120 kWp, **tanpa kredit ekspor** | Permen ESDM 2/2024 menghapus skema ekspor-impor [S2] |
| BESS | 200 kWh / 100 kW (usulan retrofit) | |
| Lift | 4 kabin, standby 1,2 kW/kabin, 0,04 kWh/perjalanan | |
| Air | 150 L/orang/hari; 2 pompa transfer 11 kW × 30 m³/jam; tangki atas 60 m³ | |
| Kolam | pompa filtrasi 3,7 kW, wajib 8 jam/hari | |
| Pencahayaan | LPD ≤ batas SNI 6197:2020; target lux lobi 200, koridor 100, parkir 50 | SNI 6197:2020 [S3] |

**Asumsi metering.** Default-nya adalah **bulk metering**: pengelola membeli listrik B-3 ber-TOU lalu menagih ulang ke penghuni. Ini umum di apartemen yang listriknya dikelola pengelola, dan membuat program fleksibilitas unit bernilai bagi gedung. Jika setiap unit memakai meter PLN sendiri, nilai program unit hanya berasal dari pemangkasan puncak; asumsi ini bisa diubah di config.

## 2. Zona dan "agen" per lokasi

| Lokasi | Zona di sim | Agen | Tuas kendali (aksi) | Yang diamati |
|---|---|---|---|---|
| Basement B1/B2 | 4 zona parkir | 4 | lampu (standby/presence/on), level exhaust fan (CO) | CO, presence, pergerakan mobil |
| Lobi GF | 1 | 1 | AC (off/23–28 °C), lampu (+daylight), ventilasi | people counter, CO₂, suhu, lux, kurir |
| Lift lobby GF + tiap lantai | 1 + F | 1 + F | AC, lampu, ventilasi | presence, waktu tunggu, kedatangan lift |
| Koridor tiap lantai | F | F | AC (jika koridor ber-AC), lampu, ventilasi | presence (PIR lama / mmWave), suhu |
| Aula (function hall) | 1 | 1 | AC + pre-cooling acara, lampu, ventilasi DCV | **kalender booking**, people counter, CO₂ |
| Gym, co-working, kids, musholla | 4 | 4 | AC, lampu, ventilasi | people counter, CO₂; musholla: puncak waktu sholat |
| Kantor pengelola + ruang paket | 1 | 1 | AC, lampu | |
| Unit hunian (opt-in ±40%) | 200 | ±80 | mode fleksibilitas: ikut penghuni / relaks +1 / relaks +2 / pre-cool −1 / matikan AC unit kosong / nyalakan sebelum pulang | presence unit, status AC (smart IR), preferensi |
| Plant (atap + basement) | — | 1 | BESS (5 level), pompa transfer 0/1/2 + pompa kolam, level charging EV, sinyal fleksibilitas 0/1/2, lift aktif 2/3/4 | SoC, level tangki, EV terhubung, PV, beban vs kontrak |

## 3. Katalog perangkat nyata per lokasi

Kolom "Protokol" menunjukkan cara perangkat masuk ke bus TowerSwarm: LoRaWAN → gateway → MQTT; BACnet/Modbus → driver edge; Zigbee/Thread → koordinator per lantai.

### 3.1 Sensor keramaian & presence

| Perangkat | Kelas | Dipakai di | Protokol | Catatan |
|---|---|---|---|---|
| **Milesight VS133** — people counter ToF + AI | penghitung orang di pintu | pintu lobi, aula, gym | LoRaWAN / PoE (VS133-P) | FOV 98°×80°, tinggi pasang ≤3,5 m, klaim akurasi s.d. 99,8%, *stitching* hingga 4 unit [S4] |
| **Butlr Heatic 2 / 2+** — sensor thermal resolusi rendah | okupansi anonim (tanpa kamera) | co-working, kids, musholla | wireless / wired | data thermal non-RGB beresolusi rendah (privasi di level hardware), TLS 1.2/AES-256 [S5] |
| **Aqara Presence Sensor FP2** — mmWave | presence multi-orang + zona | lift lobby, unit opt-in | Wi-Fi (HomeKit/Alexa/Google) | s.d. 5 orang, s.d. 30 zona/±40 m², pasang di dinding untuk multi-orang; kelas konsumen [S6] |
| Modul mmWave 24 GHz (mis. HLK-LD2410/LD2450, detektor Tuya) | presence murah | koridor, tangga | UART → ESP32 / Zigbee | dipakai juga di firmware HomeSwarm |
| Sensor PIR lama | presence legacy | koridor (50% gedung di generator) | — | **meleset untuk orang diam** → dimodelkan (miss rate lebih tinggi) |

### 3.2 Kualitas udara & termal

| Perangkat | Kelas | Dipakai di | Protokol | Catatan |
|---|---|---|---|---|
| **Milesight AM319** — 9-in-1 IAQ | CO₂, suhu, RH, TVOC, PM2.5/PM10, lux, tekanan, PIR | lobi, aula, gym, co-working | LoRaWAN kelas A | CO₂ 400–2000 ppm ±(50 ppm + 5%), layar E-ink [S7] |
| Sensor suhu/RH Zigbee (mis. Aqara T1, Sonoff SNZB-02) | suhu/RH murah | koridor, lift lobby | Zigbee | |
| Detektor CO parkir (kelas detektor gas basement, mis. seri Honeywell untuk parkir) | CO ppm | basement | 4–20 mA / Modbus | memicu exhaust fan (shield: CO > 30 ppm → fan maksimum) |
| Stasiun cuaca atap | T, RH, radiasi | atap | Modbus/RS485 | forecast PV & beban |

### 3.3 Aktuator HVAC & ventilasi

| Perangkat | Kelas | Dipakai di | Protokol | Catatan |
|---|---|---|---|---|
| VRF/VRV + gateway BACnet (kelas Daikin VRV / LG Multi V + gateway Intesis/HMS) | AC area publik | lobi, aula, gym, koridor | BACnet/IP | setpoint, on/off, mode; daya per unit indoor tidak selalu tersedia → meter panel |
| **Sensibo Air Pro** — smart AC controller (IR) | AC split via IR + sensor CO₂/TVOC | koridor, unit opt-in | Wi-Fi, REST API `home.sensibo.com/api/v2` | baca suhu/RH/IAQ, get/set status AC [S8] |
| IR blaster Tuya/Broadlink | AC split via IR (murah) | unit, ruang kecil | Wi-Fi | **open-loop** (tidak tahu AC benar-benar menyala) → lihat perangkat usulan IR-CT |
| VFD HVAC (kelas ABB ACH580) untuk exhaust/jet fan | kecepatan fan | basement | Modbus/BACnet | daya ∝ kecepatan³ (dimodelkan pangkat 2,5) |
| Damper fresh-air bermotor (kelas Belimo) | ventilasi DCV | aula, gym, lobi | BACnet/analog | kerusakan "damper macet" diinjeksi di sim |

### 3.4 Pencahayaan

| Perangkat | Kelas | Dipakai di | Catatan |
|---|---|---|---|
| Driver LED DALI-2 + sensor cahaya/presence (kelas Signify Interact, Casambi BLE mesh) | dimming + daylight harvesting | lobi, amenitas | lobi berkaca → lampu bisa mati saat siang |
| Luminer dengan sensor HF/radar terintegrasi | presence per luminer | basement, koridor, tangga | mode presence + standby 10% (jalur evakuasi **tidak boleh gelap total** — shield) |
| Smart relay/switch Zigbee | on/off grup | ruang kecil | |

### 3.5 Air, kolam, energi, EV, lift

| Perangkat | Kelas | Dipakai di | Protokol | Catatan |
|---|---|---|---|---|
| **Milesight EM400-UDL** — ultrasonik jarak/level | level tangki | tangki atas & bawah, bak sampah | LoRaWAN / NB-IoT | probe 25–1000 cm, IP67, baterai s.d. 10 tahun [S9] |
| **Grundfos Hydro MPC** — booster/transfer set | pompa air | ruang pompa | Modbus RTU/TCP, BACnet MS/TP / IP via CIM/CIU | >30 data point per poll; proteksi dry-running [S10] |
| Pompa kolam + VFD, sensor kimia kolam (kelas Blue Connect) | filtrasi 8 jam/hari | kolam | Wi-Fi/Modbus | deferrable load → digeser ke jam PV |
| Sensor bocor air (Zigbee / LoRaWAN spot & rope) | kebocoran | shaft, ruang pompa | Zigbee/LoRaWAN | |
| Meter energi panel (kelas Schneider PowerTag, Shelly Pro 3EM) | sub-metering | panel lantai, plant | Modbus/Wi-Fi | sumber label FDD (daya AC/lampu) |
| Inverter PV (kelas Huawei SUN2000 / SMA) + BESS C&I | PV & baterai | atap/ruang panel | Modbus TCP | tanpa ekspor → curtail bila surplus |
| Charger EV AC 7,4 kW ber-OCPP (kelas ABB Terra AC, Wallbox) | smart charging | B1 | OCPP 1.6J/2.0.1 (`SetChargingProfile`) | |
| **KONE DX** + API (Elevator Call, Equipment Status, Service Info) | lift terhubung | core | API KONE | penggerak regeneratif, ISO 25745 kelas A [S11]; destination control memperhitungkan jumlah penumpang menunggu [S11] |
| Otis CompassPlus (destination dispatch) | alternatif | core | integrasi akses (mis. Genetec) | [S12] |

### 3.6 Penghuni, akses, layanan

| Perangkat | Kelas | Dipakai di | Catatan |
|---|---|---|---|
| Smart parcel locker (kelas PopBox di Indonesia) | paket | lobi | mengurangi kurir menunggu di lobi |
| Terminal kepuasan 1-tombol (kelas HappyOrNot) | label kepuasan | lobi, lift lobby | sumber label nyata untuk personalisasi ComfortNet |
| Smart lock / akses kartu | presence unit (opt-in) | unit | sinyal "unit kosong" yang kuat |
| Aplikasi penghuni | opt-in, kredit fleksibilitas, override | — | override = sinyal preferensi (bandit M8) |

## 4. Arsitektur jaringan & komputasi

```text
 Sensor baterai (LoRaWAN) ──► gateway LoRaWAN (atap) ──► MQTT ─┐
 Zigbee/Thread per lantai ──► koordinator lantai ─────────────► │
 BACnet/IP (VRF, damper, pompa) ─► driver edge ───────────────► │   bus lokal per node edge
 Modbus TCP (PV, BESS, meter) ──► driver edge ────────────────► │
 OCPP (charger EV) ─────────────► CSMS lokal ─────────────────► │
 API lift (KONE/Otis) ──────────► adapter ────────────────────► ┘
                                                     │
      8 node edge (mini PC N100 / Pi 5): core(GF+B), podium(L1), 6 × kelompok lantai
      ── Zenoh P2P: Building Field Map (CRDT, decay), gossip model FL, HRW failover ──
                                                     │
      Policy MF-MAPPO (NumPy, ±95k parameter) + shield + fallback smart-RBC di setiap node
```

- **Peta Bangunan (Building Field Map)**: per zona, memuat suhu, jumlah orang, P(tidak puas), dan status AC. Peta dipublikasikan dengan kemungkinan paket hilang. Tetangga membaca nilai yang "menguap" sesuai umur datanya (sama seperti CRDT HomeSwarm). Agen tidak saling mengirim pesan langsung, cukup lewat peta.
- **Failover**: agen di node yang mati jatuh ke refleks lokal (smart-RBC di firmware/driver), sehingga lantai lain tidak terganggu.
- **FL**: FDD dan CrowdCast dilatih per gedung dan diagregasi antar-gedung (FedAvg). ComfortNet dilatih federated antar-gedung dari data ASHRAE.

## 5. Perangkat usulan (belum ada di pasar sebagai satu produk)

| Nama | Isi | Masalah yang diselesaikan | Bisa diprototipe dari |
|---|---|---|---|
| **SwarmNode-C** (node langit-langit) | ESP32-S3 + radar mmWave 60 GHz + array thermopile 8×8 + CO₂ NDIR + lux + BLE/Thread; PoE atau baterai | Produk komersial memecah sensor-sensor ini dan **tidak mengizinkan model sendiri**. SwarmNode menjalankan presence/count + FDD lokal (TinyML) dan menjadi simpul peta | modul Infineon BGT60, Panasonic Grid-EYE, Sensirion SCD41 |
| **IR-CT AC Node** | IR blaster + CT clamp split-core + probe suhu supply-air | IR blaster biasa **open-loop** (masalah R5 HomeSwarm). Dengan CT clamp, status AC terverifikasi, COP bisa diestimasi, dan filter tersumbat/kebocoran refrigeran bisa dideteksi | ESP32 + SCT-013 + DS18B20 |
| **Comfort Button** | tombol BLE 3 pilihan (dingin/pas/panas), ditempel di koridor/lift | Label kenyamanan bertempat & berwaktu untuk personalisasi ComfortNet (vote ASHRAE versi gedung) | nRF52 + coin cell |
| **Lift-Lobby Crowd Beacon** | thermopile di tiap lift lobby + integrasi hall call | Antrean per lantai → dispatch & parkir lift berbasis forecast | Grid-EYE + ESP32 |
| **Smart Chute Sensor** | level (ultrasonik) + VOC/H₂S + suhu | Jadwal pengangkutan sampah dan deteksi dini panas di chute | EM400-UDL + sensor gas |
| **Pump Health Kit** | akselerometer + arus pada pompa | Prediksi kerusakan bearing/impeller (kelas sensor kondisi industri, versi murah) | ESP32 + ADXL345 + CT |
| **Grid-aware Gateway** | penerima sinyal DR dari utilitas (program masa depan) | Gedung sebagai VPP | node edge core |

## 6. Privasi & etika

- **Tanpa kamera** di koridor/unit. Keramaian diukur dengan ToF (siluet kedalaman), thermal resolusi rendah, atau mmWave.
- Data unit hanya dari unit **opt-in**. Data mentah unit tidak keluar node lantainya; yang dibagikan hanya agregat ke peta dan pembaruan model (FL).
- Setiap aksi pada unit bisa di-override. Override dicatat sebagai preferensi, bukan dianggap "pelanggaran".
- Model kenyamanan populasi tidak memakai usia/gender (tidak ada di fitur ComfortNet).

## 7. Mode kegagalan yang dimodelkan

| Kerusakan | Efek fisik di sim | Sinyal yang tersisa untuk FDD |
|---|---|---|
| Filter AC tersumbat | kapasitas −35%·s, daya fan +15%·s | daya naik, suhu sulit mencapai setpoint |
| Kebocoran refrigeran | kapasitas −50%·s, COP −30%·s | daya per kapasitas naik, error suhu |
| Drift sensor suhu | bias ±3 °C·s | sensor tidak konsisten dengan daya AC/tetangga |
| Damper macet | level ventilasi tidak berubah | CO₂ tidak merespons perintah |
| Driver lampu rusak | lux & daya −60%·s | daya/lux < perintah |

(s = tingkat keparahan, naik linear 0→1 dalam 6–48 jam.)

## 8. Referensi produk & regulasi

- [S1] Struktur tarif B-3/TM (WBP = K × 1.035,78; LWBP 1.035,78): [CNBC Indonesia, Feb 2026](https://www.cnbcindonesia.com/news/20260203072812-4-707576/tarif-listrik-pelanggan-pln-per-kwh-terbaru-berlaku-3-februari-2026/amp); [Katadata, Sep 2026](https://katadata.co.id/amp/lifestyle/varia/6aa1f76ac3a84/daftar-lengkap-tarif-listrik-pln-terbaru-per-september-2026). Nilai K tidak tercantum di sumber tersebut; sim memakai 1,4–2,0.
- [S2] Permen ESDM No. 2/2024 PLTS atap: [ESDM](https://www.esdm.go.id/id/media-center/arsip-berita/revisi-permen-esdm-plts-atap-skema-jual-beli-listrik-dihapuskan-), [JDIH ESDM](https://jdih.esdm.go.id/storage/document/Permen%20ESDM%20Nomor%202%20Tahun%202024.pdf)
- [S3] SNI 6197:2020 konservasi energi pencahayaan: [IEA policy entry (SNI 6197:2011)](https://www.iea.org/policies/7871-sni-61972011-on-energy-conservation-for-lighting-system); nilai lobi/koridor dari tabel yang direproduksi di [prosiding UMS](https://proceedings.ums.ac.id/siar/article/download/6113/5414/11541)
- [S4] Milesight VS133: [datasheet](https://cdn.shopify.com/s/files/1/0067/0249/7890/files/vs133-datasheet-en.pdf), [VS133-P](https://resource.milesight.com/milesight/iot/document/vs133-p-datasheet-en.pdf), [halaman produk](https://milesight.com/iot/product/lorawan-sensor/vs133)
- [S5] Butlr Heatic 2: [Butlr](https://www.butlr.com/platform/heatic-2-sensor), [rilis Heatic 2+](https://www.newswire.com/news/butlr-launches-heatic-2-sensor-smart-building-technology-for-original-22484559)
- [S6] Aqara FP2: [Aqara](https://aqara.cn/us/product/presence-sensor-fp2/), [ulasan HomeKit News](https://homekitnews.com/2023/04/30/aqara-presence-sensor-fp2-review/)
- [S7] Milesight AM319: [datasheet](https://resource.milesight.com/milesight/iot/document/am319-datasheet-en.pdf), [HARDWARIO docs](https://docs.hardwario.com/milesight/sensors/milesight-am319)
- [S8] Sensibo API: [support.sensibo.com/api](https://support.sensibo.com/api/), [Home Assistant](https://www.home-assistant.io/integrations/sensibo)
- [S9] Milesight EM400-UDL: [halaman produk](https://milesight.com/iot/product/lorawan-sensor/em400-udl), [datasheet](https://cdn.shopify.com/s/files/1/0418/3749/4423/files/Milesight_EM400-UDL_Ultrasonic_Distance_Sensor_Datasheet.pdf)
- [S10] Grundfos Hydro MPC: [Grundfos](https://www.grundfos.com/us/fragments/products/hydro-mpc/explore), [brosur CIM/CIU](https://grundfos.com/content/dam/local/zh-tw/activity-assets/2023-timtos-exhibition/documents/CIM%20CIU%20Brochure.pdf)
- [S11] KONE DX & API: [KONE DX](https://www.kone.com/en/products-and-services/elevators-escalators-automatic-doors/kone-dx-class-elevators.aspx), [destination control](https://kone.us/new-buildings/advanced-people-flow-solutions/elevator-destination-control), [KONE Operational APIs](https://www.siemens.com/en-gb/products/kone-operational-api-s/)
- [S12] Otis CompassPlus: [Genetec partner hub](https://www.genetec.com/partners/partner-integration-hub/otis/compassplus-destination-dispatch)
- Data kenyamanan: ASHRAE Global Thermal Comfort Database II v2.1 — [Zenodo 4993952](https://zenodo.org/record/4993952), [Dryad](https://datadryad.org/stash/dataset/doi:10.6078/D1F671) (CC-BY-4.0)
