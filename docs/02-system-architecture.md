# 02 — Arsitektur Sistem

## 1. Gambaran umum: tiga tier

```mermaid
flowchart TB
  subgraph T0["Tier 0 — Leaf Devices (tanpa komputasi ML)"]
    L1[Lampu Tuya RGBCW]
    L2[Gorden motor Tuya]
    L3[IR Blaster → AC]
    L4[Smart plug + power meter]
    L5[Saklar / scene panel]
    L6[Smart speaker]
  end

  subgraph T1["Tier 1 — Sensor Nodes (ESP32-S3, TinyML)"]
    S1[Node Ruang Tamu<br/>mmWave + PIR + lux + SHT + mic]
    S2[Node Kamar<br/>mmWave + lux + SHT]
    S3[Node Dapur/Lorong<br/>PIR + reed + SHT]
  end

  subgraph T2["Tier 2 — Compute Peers (SBC)"]
    C1[Peer A — Pi 5 8GB + NPU<br/>role: learner + room agents]
    C2[Peer B — Pi 5 / Pi 4<br/>role: room agents + replay]
    C3[Peer C — Pi 4 / Zero 2W<br/>role: energy agent + gateway Tuya]
  end

  S1 & S2 & S3 -- "semantic events + embeddings<br/>(Zenoh / MQTT)" --> C1 & C2 & C3
  C1 <-- "gossip: model deltas,<br/>CRDT map sync" --> C2
  C2 <-- gossip --> C3
  C3 <-- gossip --> C1
  C1 & C2 & C3 -- "aksi via LAN (tinytuya) / Zigbee" --> T0
  T0 -- "state, override manual" --> C1 & C2 & C3
```

**Prinsip:**

1. **Tidak ada master tunggal.** Setiap compute peer bisa menjalankan agen ruangan mana pun. Penempatan agen ditentukan oleh *placement protocol* (§5). Jika satu peer mati, agennya di-*failover* ke peer lain dalam hitungan detik.
2. **Data mentah tetap di tempat.** Sensor node mengirim **event semantik** (misalnya `presence=0.93`, `activity=cooking:0.7`) dan **embedding**, bukan audio atau sinyal radar mentah.
3. **Graceful degradation.** Ada empat level fallback:
   - L-A: semua normal, policy MARL dan koordinasi penuh.
   - L-B: tetangga tidak terjangkau, policy lokal memakai map terakhir yang sudah *decayed*.
   - L-C: compute peer tidak ada, ESP32 menjalankan aturan lokal minimal (lampu ikut presence).
   - L-D: semua mati, perangkat Tuya tetap bisa dikontrol manual dan lewat app.

## 2. Peran agen

| Agen | Lokasi eksekusi | Observasi | Aksi | Catatan |
|---|---|---|---|---|
| **Room Agent (RA)** ×N ruangan | Compute peer (proses ringan, bisa dipindah) | Sensor ruangan, Home Field Map, pesan tetangga, sinyal harga, preferensi | Lampu (brightness, CCT), gorden (%), AC (on/off, setpoint, fan), kipas | Policy MARL, satu per ruangan, parameter shared + embedding ruangan |
| **Energy Agent (EA)** ×1 | Compute peer | Total daya, tarif, forecast PV/beban, antrian beban deferrable | *Shadow price* untuk RA, jadwal beban deferrable (mesin cuci, water heater via plug) | Koordinasi berbasis harga (gaya pasar). Bukan diktator. |
| **Perception Agent (PA)** ×M | ESP32-S3 | Sinyal sensor mentah | Event semantik dan embedding | Model TinyML int8, fine-tune last-layer on-device |
| **Learner** (role) | Peer dengan resource terbanyak | Replay buffer, model peers | Model baru (policy, persepsi, forecaster) | Role bisa pindah. Training malam hari atau saat idle. |
| **Interface Agent (IA)** | Peer + speaker/panel | Override manual, perintah suara, feedback ("terlalu terang") | Sinyal reward/preferensi, goal/constraint baru | Opsional: LLM lokal untuk NL → goal |
| **Guardian (Shield)** | Di setiap peer, inline sebelum aktuasi | Aksi usulan + state | Aksi aman (dimodifikasi jika perlu) | Deterministik, bisa diaudit, selalu aktif |

## 3. Home Field Map (stigmergi berbasis CRDT)

Ini adalah "peta swarm" milik rumah. Setiap agen **menulis** observasi parsialnya dan **membaca** peta gabungan sebagai bagian dari observasinya.

### 3.1 Struktur

```text
HomeFieldMap = Map<(zone_id, field), Cell>
Cell = {
  value:      float | vector      # mis. occupancy_prob, temp, lux, activity_probs[K]
  confidence: float [0..1]
  ts:         hybrid logical clock (HLC)
  source:     node_id
  ttl/decay:  λ_field             # "penguapan feromon"
}
```

Field per zona: `occupancy_prob`, `n_people_est`, `activity_probs`, `temp`, `rh`, `lux_ambient`, `next_zone_prob` (prediksi transisi), `comfort_debt` (akumulasi ketidaknyamanan), `anomaly_score`, `device_states`, `intent` (aksi yang direncanakan agen, untuk menghindari konflik).

### 3.2 Semantik merge
- Tiap cell adalah **LWW-register** berbasis HLC, dengan aturan tambahan: jika ada dua tulisan berdekatan (< Δt) dari sumber berbeda, lakukan **fusi berbobot confidence**, bukan sekadar last-writer-wins.
- **Decay:** `confidence(t) = confidence₀ · exp(-λ·(t - ts))`. Observasi lama otomatis kehilangan pengaruh. Ini analog dengan penguapan feromon dan membuat sistem tahan terhadap sensor yang mati diam-diam.
- **Fusi terpelajar (opsional, E15):** GNN kecil di atas *home graph* (node = zona/sensor, edge = adjacency fisik) yang mengestimasi field di zona tanpa sensor. Contoh: lorong tanpa sensor, okupansinya diestimasi dari transisi ruang tamu → kamar.

### 3.3 Mengapa CRDT
- Replikasi tanpa koordinator; tetap konsisten setelah partisi jaringan pulih.
- Ukurannya kecil (puluhan zona × belasan field), sehingga sinkronisasi penuh beberapa KB per detik masih ringan.
- Bisa divisualisasikan langsung di dashboard, dan visual ini menjadi bagian demo yang paling menarik.

## 4. Jaringan & messaging

| Lapisan | Pilihan utama | Alternatif | Alasan |
|---|---|---|---|
| Transport P2P antar compute peer | **Eclipse Zenoh** (pub/sub/query, peer-to-peer, ringan) | NATS cluster, MQTT broker per peer + bridge | Zenoh dirancang untuk edge/robotik dan mode peer tanpa broker, cocok dengan konsep swarm |
| Sensor node → peer | MQTT (ESPHome/Arduino) atau Zenoh-Pico | ESP-NOW ke gateway | MQTT paling mudah di ESP32; Zenoh-Pico untuk eksperimen lanjutan |
| Peer → Tuya | **tinytuya** / local-tuya via LAN (UDP 6666/6667/7000, TCP 6668) | Zigbee (Tuya ZB + Zigbee2MQTT) | Kontrol lokal tanpa cloud setelah local key didapat sekali |
| Serialisasi | MessagePack / CBOR | Protobuf | Ringkas, schema-light |
| Clock | Hybrid Logical Clock + NTP lokal (chrony di salah satu peer) | — | Ordering event CRDT |

**Topik utama** (dengan prefix `hs/`):

```text
hs/sense/{zone}/{node}/event        # event semantik dari ESP32
hs/map/delta                        # delta CRDT
hs/agent/{zone}/intent              # aksi yang direncanakan (anti-konflik)
hs/agent/{zone}/msg                 # pesan terpelajar (E5), dibatasi byte
hs/energy/price                     # shadow price dari Energy Agent
hs/act/{device}/cmd                 # perintah ke aktuator (setelah shield)
hs/user/override                    # override manual dan feedback
hs/learn/gossip/{model}             # pertukaran bobot/delta model
hs/sys/heartbeat/{node}             # liveness, resource (CPU, RAM, suhu SoC)
hs/sys/placement                    # siapa menjalankan agen apa
```

## 5. Placement & failover agen (task allocation gaya swarm)

- Setiap peer mem-*broadcast* heartbeat setiap 1 detik berisi resource (CPU idle, RAM bebas, suhu SoC, ada NPU atau tidak).
- Penempatan memakai **rendezvous hashing** (HRW) dengan bobot kapasitas: `owner(agent) = argmax_peer hash(agent, peer) · capacity(peer)`. Semua peer menghitung hasil yang sama tanpa koordinator.
- Jika heartbeat owner hilang selama > 3 detik, peer berikutnya dalam urutan HRW mengambil alih. State agen (hidden RNN, buffer kecil) direplikasi lewat CRDT/snapshot sehingga takeover terjadi *warm*.
- **Role learner** dialokasikan dengan *contract-net* sederhana. Saat jendela training tiba, peer menawarkan "bid" berdasarkan resource. Pemenang menjalankan training lalu menyebarkan hasilnya lewat gossip. Jika pemenang mati di tengah jalan, checkpoint terakhir diambil alih peer lain.

## 6. Learning loops (tiga kecepatan)

```mermaid
flowchart LR
  subgraph Fast["Fast loop (ms–detik)"]
    A1[ESP32 inferensi persepsi] --> A2[RA policy forward] --> A3[Shield] --> A4[Aktuasi]
  end
  subgraph Medium["Medium loop (menit–jam)"]
    B1[Override / feedback] --> B2[Bandit preferensi update]
    B3[Replay buffer append]
    B4[ESP32 last-layer fine-tune<br/>RAM, checkpoint jarang]
  end
  subgraph Slow["Slow loop (malam / idle)"]
    C1[Kalibrasi digital twin<br/>sysid termal, model okupan] --> C2[MARL training<br/>sim + replay offline]
    C3[FL/Gossip persepsi] --> C4[Distilasi → student int8]
    C2 & C4 --> C5{Gate: evaluasi sim<br/>+ tes safety}
    C5 -- lulus --> C6[Canary 1 ruangan → rollout]
    C5 -- gagal --> C7[Tolak, simpan log]
  end
  Fast --> B3
  B3 --> C2
```

## 7. MLOps on-prem

- **Model registry** lokal: direktori versi + manifest (hash, metrik eval, versi dataset/sim, tanda tangan ed25519 milik peer yang melatih). Peer menolak model yang tidak bertanda tangan valid.
- **Gate** sebelum deploy: (a) skor sim ≥ model saat ini − toleransi, (b) 0 pelanggaran shield pada suite skenario uji, (c) latensi inferensi ≤ budget.
- **Canary & rollback:** deploy ke 1 ruangan selama 24 jam. Jika override rate naik > X%, lakukan rollback otomatis.
- **Telemetry:** InfluxDB/TimescaleDB + Grafana (di satu peer, direplikasi ringan) dan dashboard Home Field Map (web, real-time).
- **Eksperimen offline:** MLflow atau W&B di laptop/PC (bukan di Pi).

## 8. Keamanan sistem

- Jaringan IoT dipisah (VLAN/SSID khusus). Tuya diblokir dari internet setelah local key didapat (opsional, uji dulu).
- mTLS / Zenoh access control antar peer; kunci per node.
- Shield bersifat **hard-coded** dan tidak bisa diubah model. Model hanya bisa mengusulkan aksi.
- Log audit untuk setiap aksi: siapa yang mengusulkan, apa yang diubah shield, dan alasannya.

## 9. Architecture Decision Records (ringkas)

| ADR | Keputusan | Alternatif ditolak | Alasan |
|---|---|---|---|
| 001 | Agen per **ruangan**, bukan per perangkat | Agen per perangkat | Jumlah agen lebih sedikit dan kredit reward lebih jelas. Granularitas per-perangkat diuji sebagai ablation (E1b). |
| 002 | **CTDE** (MAPPO sebagai algoritma utama) | Fully independent / fully central | Seimbang antara kinerja dan eksekusi desentral; sudah teruji di literatur |
| 003 | **CRDT map** sebagai medium koordinasi utama | Consensus (Raft) untuk state | Tidak butuh leader dan tahan partisi; konsistensi eventual sudah cukup untuk kontrol rumah |
| 004 | **Zenoh** untuk P2P | MQTT broker tunggal | Broker tunggal adalah single point of failure, yang bertentangan dengan tujuan proyek |
| 005 | **Federated distillation** untuk lintas-tier | FedAvg satu arsitektur | ESP32 dan Pi tidak bisa memakai arsitektur yang sama |
| 006 | LLM hanya sebagai **goal translator** | LLM sebagai kontroler | Latensi, determinisme, keselamatan |
| 007 | Bobot fine-tune ESP32 disimpan di **RAM/PSRAM**, checkpoint ke flash maks. 1×/jam | Tulis tiap step | Risiko keausan flash (lihat literatur TinySLFL) |
| 008 | Simulator L1 ditulis di **JAX** (fungsional, padding + mask) | NumPy dulu | Mava (Sable/MAT), purejaxql (PQN), dan JaxMARL butuh env JAX untuk training end-to-end di GPU. Lihat [14](14-rl-algorithms.md) §7 |
| 009 | Evaluasi memakai **HomeScore** (KPI tetap, dinormalisasi RBC), terpisah dari reward training | Membandingkan return | Reward shaping dan HPO tidak boleh "mengakali" perbandingan. Lihat [16](16-experiment-setup.md) §2 |
