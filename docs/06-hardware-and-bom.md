# 06 — Hardware & Bill of Materials

> Harga tidak dicantumkan karena cepat berubah dan bergantung pada toko. Cek di marketplace lokal. Kolom "Prioritas" menunjukkan **MVP** (wajib untuk demo inti), **Full** (versi lengkap), atau **Opt** (opsional).

## 1. Tier 2 — Compute peers

| Item | Jumlah | Prioritas | Peran | Alternatif |
|---|---|---|---|---|
| Raspberry Pi 5 8GB + active cooler + PSU 27W resmi | 1 | MVP | Learner utama, room agents, goal translator LLM | Orange Pi 5 (RK3588, NPU 6 TOPS), Jetson Orin Nano (GPU, CUDA) |
| AI accelerator untuk Pi 5 (Raspberry Pi AI Kit/HAT+ berbasis Hailo) | 1 | Opt | Inferensi model persepsi/teacher lebih cepat | Coral USB TPU |
| Raspberry Pi 5 4GB **atau** Pi 4 4GB | 1 | MVP | Peer B: room agents, replay buffer, telemetry | Mini PC bekas (N100) |
| Raspberry Pi 4 2GB / Pi Zero 2 W | 1 | Full | Peer C: energy agent, gateway Tuya, cadangan failover | Pi 3B+ |
| NVMe SSD (via HAT) atau USB SSD 128–256GB | 1–2 | MVP | Replay buffer, telemetry (microSD cepat aus) | microSD A2 berkualitas (minimal) |
| Switch gigabit kecil + kabel LAN | 1 | Full | Backbone stabil antar-peer (WiFi untuk sensor saja) | — |
| UPS mini / power bank PD untuk 1 Pi | 1 | Opt | Demo ketahanan listrik | — |

**Minimal untuk mulai:** 2× Pi (satu 8GB) sudah cukup untuk membuktikan desentralisasi dan failover. Peer ke-3 membuat demo "cabut satu node" lebih meyakinkan.

## 2. Tier 1 — Sensor nodes (ESP32-S3)

Per node (target 3–4 node: ruang tamu, kamar, dapur/lorong, opsional kamar 2):

| Komponen | Fungsi | Prioritas | Catatan |
|---|---|---|---|
| ESP32-S3 dev board **dengan PSRAM** (N16R8 atau sejenisnya) | MCU + WiFi, vektor instruksi untuk NN (ESP-NN) | MVP | PSRAM penting untuk buffer training on-device |
| HLK-LD2410 (B/C) mmWave 24 GHz | Presence termasuk orang diam, jarak per gate | MVP | Kunci untuk mengatasi kelemahan PIR |
| PIR (AM312 / HC-SR501) | Deteksi gerak cepat | MVP | Fusi dengan mmWave |
| SHT31 / SHT40 atau BME280 | Suhu & RH | MVP | SHT lebih akurat untuk RH |
| BH1750 / VEML7700 | Lux | MVP | VEML7700 rentang lebih lebar |
| INMP441 I2S mic | Sound event (fitur saja, tanpa rekaman) | Full | Pastikan firmware tidak menyimpan atau mengirim audio |
| Reed switch / sensor pintu | Pintu dan jendela | Full | Bisa pakai sensor pintu Tuya/Zigbee |
| INA219 / INA226 | Ukur energi ESP32 untuk E13 | Opt | Cukup 1 untuk benchmark |
| Casing 3D print / kotak proyek + PSU 5V USB | — | MVP | Ventilasi agar sensor suhu tidak terbaca panas board |

Opsional: **ESP32-S3-BOX / Home Assistant Voice PE** sebagai Interface Agent suara.

### Wiring ringkas per node

```text
ESP32-S3
 ├─ I2C (SDA/SCL): SHT31 (0x44), BH1750 (0x23)/VEML7700 (0x10)
 ├─ UART1 (RX/TX): LD2410 (256000 baud default; bisa diturunkan)
 ├─ GPIO (input, pull-down): PIR OUT, reed switch
 ├─ I2S (SCK/WS/SD): INMP441
 └─ 5V USB PSU (≥1A, LD2410 butuh 5V)
```

> Tempatkan sensor suhu **jauh** dari ESP32 dan LD2410 (keduanya menghasilkan panas). Bila perlu, gunakan kabel pendek ke luar casing.

## 3. Tier 0 — Leaf devices (Tuya / Zigbee)

| Perangkat | Jumlah | Prioritas | Catatan kontrol lokal |
|---|---|---|---|
| Lampu Tuya WiFi RGBCW (dimmable + CCT) | 3–5 | MVP | tinytuya, data point brightness/temp/mode |
| Smart plug Tuya **dengan power monitoring** | 2–3 | MVP | Ukur daya AC/kipas/TV, dan estimasi state AC IR |
| IR blaster Tuya (universal remote) | 1–2 | MVP | Kontrol AC dan TV; **open-loop** (tidak ada state feedback) |
| Motor gorden Tuya (rel atau roller) | 1 | Full | Posisi 0–100% |
| Saklar dinding Tuya (atau scene switch) | 1–2 | Full | Sumber override manual |
| Panel/scene controller (Zigbee/WiFi) | 1 | Opt | Input feedback cepat ("terlalu terang" atau "pas") |
| Zigbee coordinator (Sonoff ZBDongle-E / SLZB-06) | 1 | Opt | Jika memakai perangkat Zigbee (lebih andal dan latensi stabil) |
| Kipas angin dengan smart plug | 1 | Opt | Aktuator komfort murah |

**Catatan Tuya:**
1. Aktivasi perangkat di app Smart Life/Tuya terlebih dahulu.
2. Ambil **local key** sekali via `tinytuya wizard` (butuh akun developer Tuya IoT).
3. Kontrol LAN membutuhkan UDP 6666/6667/7000 dan TCP 6668 terbuka di jaringan IoT.
4. Firmware update dari Tuya kadang mengubah versi protokol (3.3 → 3.4/3.5) atau me-reset local key. Siapkan prosedur re-fetch key, dan pertimbangkan memblokir internet untuk perangkat setelah setup (uji dulu).
5. Alternatif yang lebih "bersih": perangkat **Zigbee** via Zigbee2MQTT, atau perangkat yang bisa di-flash ESPHome.

## 4. Peralatan kerja

- Multimeter, breadboard, kabel jumper, solder (opsional).
- Logic analyzer murah (debug UART LD2410), opsional.
- Laptop/PC dengan GPU (atau akses Colab/Kaggle) untuk training MARL.
- Router dengan dukungan VLAN/SSID tamu untuk jaringan IoT terpisah.

## 5. Layout rumah uji (contoh)

```text
+------------------+-----------+
|   Kamar (Z2)     | KM (tanpa |
| S-node B, AC#1,  |  sensor)  |
| lampu, gorden    |           |
+--------+---------+-----------+
| Lorong | Ruang Tamu/Keluarga |
| (Z4,   | (Z1) S-node A, AC#2,|
| lampu, | lampu×2, gorden, TV |
| PIR)   | plug, speaker       |
+--------+---------------------+
| Dapur (Z3) S-node C, lampu,  |
| plug rice cooker/dispenser   |
+------------------------------+
Peer A (Pi5 8GB) → rak TV ruang tamu
Peer B (Pi5/Pi4) → kamar
Peer C (Pi4/Zero) → dekat router
```

Zona tanpa sensor (KM, sebagian lorong) sengaja dibiarkan untuk menguji estimator map (E15).

## 6. Keselamatan listrik

- **Jangan** merakit sendiri aktuator 220V. Gunakan smart plug atau saklar bersertifikat.
- Patuhi batas daya smart plug (AC 1 PK umumnya ~700–900W saat running, dan lonjakan saat start lebih tinggi). Pilih plug dengan rating yang memadai, atau pantau daya AC tanpa mengontrolnya lewat plug (kontrol tetap via IR).
- Shield software mencakup batas daya total, tetapi MCB fisik tetap menjadi proteksi utama.
