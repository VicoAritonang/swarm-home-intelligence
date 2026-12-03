# 12 — Katalog Smart Device & Device Abstraction

Dokumen ini merinci **setiap perangkat** yang dipakai, termasuk kemampuannya, data point, cara kontrol, agen yang mengontrolnya, dan model simulasinya. Daftar belanja dan prioritas ada di [06](06-hardware-and-bom.md).

> Kode kategori dan data point (DP) Tuya di bawah adalah **contoh umum**. Setiap model bisa berbeda. **Verifikasi per perangkat** dengan `python -m tinytuya scan` + dump status DP, atau lewat halaman perangkat di Zigbee2MQTT.

## 1. Kelas perangkat

| Kelas | Contoh produk | Kategori Tuya (umum) | Protokol | Dikontrol oleh | Diamati oleh | Model sim |
|---|---|---|---|---|---|---|
| **Lampu RGBCW** | Bulb LED 9–12 W, dimmable + CCT | `dj` | WiFi (tinytuya) / Zigbee | Room Agent | M6 (state) | `LampModel` |
| **Lampu strip/indirect** (opsional) | LED strip controller | `dd` | WiFi | Room Agent | — | `LampModel` |
| **Gorden motor** | Motor rel atau roller blind | `cl` | WiFi / Zigbee | Room Agent | M6 | `CurtainModel` |
| **IR blaster → AC** | Universal IR remote | `wnykq` | WiFi | Room Agent | M13 (estimasi) | `ACModel(ir_open_loop=True)` |
| **Smart plug + power meter** | Plug 10/16 A dengan pengukuran daya | `cz` | WiFi / Zigbee | Room/Energy Agent | M5b, M13, M9 | `PlugModel` |
| **Saklar dinding** | Saklar 1–3 gang | `kg` | WiFi / Zigbee | Penghuni (override) | IA (Interface Agent) | `SwitchModel` → event override |
| **Scene panel / button** | Scene switch 4 tombol | `wxkg` (umum Zigbee) | Zigbee | Penghuni (feedback) | IA | `PanelModel` |
| **Smart speaker** | ESP32-S3-BOX / HA Voice PE | — | WiFi (lokal) | IA | IA | `SpeakerModel` (perintah sintetis) |
| **Kipas angin** (via plug) | Kipas berdiri | `cz` / `fs` | WiFi | Room Agent | — | `FanModel` |
| **Sensor suhu/RH Tuya** (pembanding) | Sensor baterai | `wsdcg` | Zigbee | — | Map | `SensorModel` |
| **Sensor pintu** | Kontak magnet | `mcs` | Zigbee | — | Map, M9 | `DoorModel` |
| **Presence mmWave Tuya** (alternatif DIY) | Sensor 24 GHz Zigbee (contoh: ZG-204ZM PIR+radar, ZY-M100) | `hps` | Zigbee | — | Map | `SensorModel(mmwave)` |
| **Sensor node HomeSwarm** | ESP32-S3 DIY (lihat §3) | — | WiFi (MQTT/Zenoh-Pico) | — (menjalankan M1/M2-S/M3/M9-L) | Map | `SensorNodeModel` |
| **Perangkat virtual (sim saja)** | PV atap, baterai rumah, water heater pintar | — | — | Energy Agent | — | `PVModel`, `BatteryModel`, `DeferrableLoad` |

### Contoh DP Tuya umum (verifikasi per perangkat)

| Kelas | DP code (Tuya standard instruction set) | Tipe / rentang |
|---|---|---|
| Lampu | `switch_led`, `work_mode` (white/colour/scene), `bright_value_v2` (10–1000), `temp_value_v2` (0–1000), `colour_data_v2` (HSV) | bool / enum / int |
| Plug | `switch_1`, `cur_power` (0.1 W), `cur_voltage` (0.1 V), `cur_current` (mA), `add_ele` (energi kumulatif) | bool / int |
| Gorden | `control` (open/stop/close), `percent_control` (0–100), `percent_state` (0–100) | enum / int |
| Sensor suhu | `va_temperature` (×0.1 °C), `va_humidity` (%) | int |
| Pintu | `doorcontact_state` | bool |
| IR | kirim kode IR hasil *learning* atau library brand AC (API berbeda per model) | — |

**Catatan Zigbee:** beberapa sensor presence Tuya Zigbee mengirim laporan tiap detik tanpa bisa diatur, sehingga bisa membanjiri jaringan Zigbee. Pilih model yang laporannya bisa dikonfigurasi atau batasi jumlahnya.

## 2. Penempatan di rumah uji (preset `real_home_v1`)

| Zona | Tipe | Aktuator | Sensor | Catatan |
|---|---|---|---|---|
| Z1 Ruang tamu/keluarga | living | 2× lampu RGBCW, 1× gorden, AC#2 (IR), TV (plug), kipas (plug) | Node A: LD2410, PIR, SHT31, VEML7700, INMP441 | Peer A di sini; speaker |
| Z2 Kamar tidur | bedroom | 1× lampu RGBCW, 1× gorden, AC#1 (IR + plug monitor) | Node B: LD2410, SHT31, VEML7700 | Mode tidur, M8 kuat di sini |
| Z3 Dapur | kitchen | 1× lampu, plug rice cooker/dispenser (pantau saja) | Node C: PIR, SHT31, BH1750, reed (pintu belakang) | Beban deferrable (mis. water heater) |
| Z4 Lorong | corridor | 1× lampu | PIR (dari Node C atau kecil) | Antisipasi transisi |
| Z5 Kamar mandi | bathroom | — | — (tanpa sensor) | Diestimasi oleh map (E15) |
| Global | — | Saklar dinding Z1/Z2, scene panel | Sensor pintu utama, CT/plug daya total (opsional) | Override & feedback |

## 3. Sensor node HomeSwarm (spesifikasi firmware)

| Sensor | Bus | Sampling | Diproses menjadi | Dikirim |
|---|---|---|---|---|
| LD2410 (engineering mode) | UART | 10 Hz | Input M1 | Tidak (mentah); hanya event M1 |
| PIR | GPIO interrupt | event | Input M1, M2-S | Event `pir` (debounce 2 detik) |
| SHT31 | I2C | 0.2 Hz | Rata-rata 1 menit | `temp_c, rh` tiap 1 menit atau saat Δ > 0.2 °C |
| VEML7700 / BH1750 | I2C | 1 Hz | Rata-rata 10 detik | `lux` tiap 10 detik atau saat Δ > 10% |
| INMP441 | I2S | 16 kHz | log-mel → M3 | Hanya probabilitas kelas M3 |
| Reed | GPIO | event | — | Event `door` |

**Pesan semantic event** (MessagePack, ~60–120 byte):

```json
{"v":1,"ts":"HLC","node":"node-a","zone":"Z1",
 "presence_p":0.94,"n_est":[0.05,0.80,0.12,0.03],
 "act_emb":[32 x int8], "act_p":[10 x u8],
 "sound_p":[8 x u8], "anomaly":0.03,
 "temp_c":27.4,"rh":68,"lux":182,"model":"M1-1.2.0/M2S-0.4.1"}
```

## 4. Device Abstraction Layer (sama untuk sim dan nyata)

Setiap perangkat dideskripsikan oleh **DeviceSpec** dan dikontrol lewat **capability**. Policy hanya melihat capability, bukan merek. Ini juga yang membuat policy GNN bisa ditransfer antar rumah.

```yaml
# configs/home/real_home_v1/devices.yaml (rencana)
devices:
  - id: lamp_z1_a
    zone: Z1
    class: lamp
    capabilities:
      brightness: {type: discrete, values: [0, 10, 25, 50, 75, 100]}
      cct_k:      {type: discrete, values: [2700, 4000, 6000]}
    physics: {lumen_max: 1055, power_w_max: 12}
    backend: {kind: tuya_lan, device_id: "<id>", ip: "<ip>", version: "3.4",
              dp_map: {on: switch_led, bri: bright_value_v2, cct: temp_value_v2},
              scale: {bri: [10, 1000], cct: [0, 1000]}}
  - id: ac_z2
    zone: Z2
    class: ac
    capabilities:
      power:    {type: discrete, values: [off, on]}
      setpoint: {type: discrete, values: [22, 23, 24, 25, 26, 27, 28]}
      fan:      {type: discrete, values: [auto, low, high]}
    physics: {cooling_kw_nominal: 2.6, cop_nominal: 3.2, inverter: false}
    backend: {kind: tuya_ir, remote_id: "<id>", codeset: "brand_x", feedback: plug_z2_ac}
    shield: {min_on_s: 300, min_off_s: 180, max_changes_per_10min: 3}
```

Interface Python (rencana `homeswarm/core/devices.py`):

```python
class Device(Protocol):
    spec: DeviceSpec
    def apply(self, cmd: Command) -> CommandResult: ...      # nyata: tinytuya/zigbee; sim: update state
    def read_state(self) -> DeviceState: ...                  # nyata: polling/push; sim: state + noise
```

## 5. Mode kegagalan per perangkat (dimodelkan di sim)

| Perangkat | Kegagalan | Probabilitas di sim (default) | Mitigasi runtime |
|---|---|---|---|
| Tuya WiFi | Perintah hilang / timeout | 1–3% per perintah | Retry 2× + verifikasi state |
| Tuya WiFi | Offline beberapa menit | 0.5 kejadian/hari | Masking aksi; map menandai `unavailable` |
| Tuya | Local key berubah | jarang (event) | Alarm ke dashboard; prosedur re-fetch |
| IR → AC | Tidak terkirim / remote fisik dipakai | 2% / event penghuni | M13 desync detection + re-send |
| Gorden | Macet / posisi tidak akurat ±5% | 0.5% | Baca `percent_state` |
| Sensor node | Reboot / WiFi putus | 0.2 kejadian/hari | Heartbeat; decay map |
| Sensor | Stuck / drift | dijadwalkan (SC-07) | M9 + decay |
