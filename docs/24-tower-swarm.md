# 24 — Hive: Swarm yang Benar-Benar Terdesentralisasi (TowerSwarm)

Dokumen ini menjelaskan arsitektur **Hive** (`homeswarm/tower/hive.py`, `hive_train.py`) yang menggantikan "satu policy datar" (MF-MAPPO, docs/22 §3) dengan swarm dalam tiga makna sekaligus. Dokumen ini juga mencatat **seberapa terdesentralisasi** setiap varian secara jujur, serta cara menjalankan eksperimen multi-seed dari Lab.

## 1. Tiga lapis swarm

```text
                         ┌──────────── SWARM AREA (hive) ─────────────┐
   zona (semua, termasuk │ encoder area  →  pesan 16-d  ──► Peta Bangunan (lossy, umur, node mati)
   unit pasif)           │       ▲                              │
                         │       └── rata-rata pesan: tetangga · lantai · gedung
                         └──────────────────────┬────────────────────┘
                                                ▼ fusi
             ┌──────────────── SWARM PERANGKAT (spesies) ────────────────┐
             │ AC · lampu · ventilasi · unit-flex · BESS · pompa · EV ·   │  satu "otak" per jenis
             │ sinyal fleksibilitas · lift                                │  perangkat, dipakai semua
             └────────────────────────────────────────────────────────────┘  instance di gedung
                                                ▼
             ┌──────────────── SWARM LEARNING (node edge) ───────────────┐
             │ tiap node edge punya salinan parameter sendiri → PPO lokal │
             │ → gossip ring dengan node tetangga (tanpa server)          │
             │ → federasi per peran antar-gedung (core/podium/lantai)     │
             └────────────────────────────────────────────────────────────┘
```

1. **Swarm perangkat (spesies).** Ada 9 kepala kebijakan kecil (128→64→7), satu per jenis perangkat. Semua AC area publik di gedung memakai kepala AC yang sama, semua grup lampu memakai kepala lampu, dan seterusnya. Bila gedung lain bergabung (federasi), mereka berbagi "spesies" yang sama. Ini realisasi dari "1 jenis device sharing".
2. **Swarm area (hive).** Setiap zona fisik menjalankan encoder area (71→192→128) dan memancarkan pesan 16-d. Ini termasuk unit yang tidak ikut program fleksibilitas: sensornya tetap ada dan tetap berkontribusi. Penerima merata-ratakan pesan dari (a) tetangga graf (unit sebelah, koridor, lantai atas/bawah), (b) semua zona di lantai yang sama, dan (c) seluruh gedung. Pesan berjalan di Peta Bangunan yang sama dengan medan stigmergi: paket hilang dan node mati menghapus pengirim. Training memakai *message dropout* 5% supaya swarm tetap berjalan saat pesan hilang. Ini realisasi dari "1 area sharing".
3. **Swarm learning (node edge).** Dalam mode `dec`, setiap node edge di setiap gedung memegang salinan lengkap: parameter, statistik observasi, normalisasi nilai, dan state Adam. Node menghitung update PPO **hanya dari agen yang ia host**, lalu:
   - **gossip ring** di dalam gedung: θᵢ ← ⅓(θᵢ + θ_prev + θ_next) di antara node aktif. Matriksnya *doubly-stochastic*, sehingga rata-rata swarm terjaga dan jarak konsensus menyusut (diuji di `tests/tower/test_hive.py`);
   - **federasi per peran** setiap 5 update: node dengan peran yang sama (0 = core basement/GF/plant, 1 = podium, 2–7 = kelompok lantai) dirata-ratakan antar-gedung;
   - **gradien pesan ala DIAL**: gradien loss penerima mengalir balik ke encoder pengirim lewat link peer yang sama (back-channel). Tidak ada server parameter dan tidak ada critic global.

## 2. Seberapa terdesentralisasi setiap varian? (jujur)

| Varian | Eksekusi | Critic | Parameter saat training | Komunikasi saat eksekusi |
|---|---|---|---|---|
| `mfmappo` | lokal per agen | **terpusat** (agregat gedung, mean-field) | satu salinan bersama | medan peta (stigmergi) |
| `ippo` | lokal | lokal | satu salinan bersama | medan peta |
| `hive` | lokal per zona/node | lokal + pesan | **satu salinan bersama** (ablasi arsitektur) | pesan yang dipelajari + peta |
| **`hive_dec`** | lokal per zona/node | **lokal per node** (obs + pesan yang diterima) | **salinan per node edge**, gossip + federasi peran | pesan yang dipelajari + peta |
| `hive_dec_nomsg` | lokal | lokal per node | per node + gossip | hanya medan peta (pesan = 0) |
| `hive_dec_isolated` | lokal | lokal per node | per node, **tanpa gossip / federasi** | pesan |

Catatan kejujuran:

- Training tetap berjalan dalam **satu proses JAX** yang *mensimulasikan* 8 gedung × 8 node = 64 salinan. Isolasi data, gradien, dan statistik per node dijaga secara matematis (salinan hanya bercampur lewat gossip/federasi). Tidak ada jaringan sungguhan saat training.
- Pesan dihitung dari observasi zona pada langkah yang sama. Ini mengasumsikan protokol dua fase per langkah 5 menit (sense → kirim pesan → terima → bertindak). Dengan Zenoh latensinya milidetik, jauh di bawah 5 menit.
- Gradien DIAL membutuhkan back-channel selama training. Saat **eksekusi** tidak ada gradien; yang dikirim hanya pesan 16 float (64 byte) per zona per 5 menit.
- Evaluasi `deploy` memakai parameter **node-nya sendiri** (salinan gedung 0, per peran). Evaluasi `consensus` memakai rata-rata swarm, sehingga keduanya dilaporkan.
- Port NumPy Hive untuk node Pi/mini-PC (seperti `policy_np.py` di HomeSwarm) belum dibuat.

## 3. Ukuran & biaya komunikasi

| Komponen | Parameter |
|---|---|
| Encoder area | 38.912 |
| Pesan | 2.064 |
| Fusi | 22.656 |
| 9 kepala spesies | 78.399 |
| Critic lokal | 48.513 |
| **Total per node** | **190.544 (≈0,76 MB float32; ≈0,19 MB int8)** |

- Eksekusi: 64 B pesan per zona per 5 menit, ±250 zona ≈ 16 KB per 5 menit per gedung.
- Gossip: setiap update, satu node mengirim salinannya ke 2 tetangga ≈ 1,5 MB. Pada deployment nyata update bisa harian, jadi beban ini kecil.

## 4. Konfigurasi learner

PPO sama seperti MF-MAPPO (γ 0,98; λ 0,95; clip 0,2; 4 epoch × 4 minibatch; lr 3e-4; entropi 0,01 → 0,002). Bedanya:

- normalisasi nilai, advantage (per tipe agen), dan observasi dilakukan **per salinan**;
- clipping gradien **per salinan**, bukan global, karena clipping global akan menjadi operasi terpusat;
- minibatch per waktu (semua gedung dalam minibatch), sehingga setiap salinan melihat datanya sendiri.

## 5. Eksperimen (ET9) & cara menjalankan

Semua run menulis ke `reports/raw/tower/train/<varian>_s<seed>/`. Kurva validasi, checkpoint terbaik, dan jarak konsensus tercatat di `log.jsonl`.

**Dari web (direkomendasikan):**

```powershell
.\hs.ps1 lab              # buka http://localhost:8090 → tab "Eksperimen ▶"
```

Pilih preset **Paket mahal**, atur jumlah training paralel (2 untuk Ryzen 5700G / 16 GB), lalu tekan **Start**. Satu run hive_dec memakai ±3 GB RAM (commit ±4 GB), dan Lab menonaktifkan pilihan paralel yang tidak muat di RAM. Antrean berjalan di background. Setelah semua training selesai, evaluasi ET2 (semua seed + konsensus), robustness ET6/ET7, sensitivitas ET8, validasi simulator, laporan, dan data Lab berjalan otomatis berurutan. Progres, ETA, kurva validasi live, dan log terlihat di tab yang sama.

**Dari terminal:**

```powershell
.\hs.ps1 tower-train --variant hive_dec --seed 0 --steps 40e6
.\hs.ps1 tower-eval --eid et2 --all-ckpts --consensus
.\hs.ps1 tower-robust; .\hs.ps1 py scripts/tower/run_sensitivity.py; .\hs.ps1 tower-report
```

Estimasi waktu per run 40 juta agent-step (CPU, satu run sendirian; dua paralel ≈ ×1,35 per run). Angka ini diukur di Ryzen 7 8845HS; Ryzen 5700G kemungkinan 10–30% lebih lambat.

| Varian | ± menit |
|---|---|
| mfmappo / ippo | 75 |
| hive | 90 |
| hive_dec | 115 |
| hive_dec_nomsg / isolated | 100–110 |

Paket mahal (12 run + pasca-proses) ≈ 12–15 jam dengan 2 run paralel.

## 6. Pertanyaan & kriteria

| ID | Pertanyaan | Kriteria |
|---|---|---|
| ET9a | Arsitektur swarm (spesies + pesan) vs kebijakan datar | `hive` ≤ `mfmappo` (IQM total termoneter) |
| ET9b | Biaya desentralisasi penuh | `hive_dec` − `hive` ≤ 0,02 |
| ET9c | Nilai pesan antar-area | `hive_dec` < `hive_dec_nomsg` |
| ET9d | Nilai swarm learning (gossip + federasi) | `hive_dec` < `hive_dec_isolated` |
| ET9e | Model per node vs rata-rata swarm | `deploy` − `consensus` ≤ 0,01 |
| ET6 (ulang) | Node mati / peta lossy pada Hive | degradasi ≤ 5% |

Verdict otomatis ada di `reports/TOWER_RESULTS.md` §11.

## 7. Hasil awal (smoke test, BUKAN hasil laporan)

Pada 0,75 juta agent-step (1 seed, 8 gedung validasi × 2 hari), `hive_dec` mencapai return validasi −4.499 (smart-RBC −4.255). MF-MAPPO pada titik yang sama berada di sekitar −5.200. Jarak konsensus tetap kecil (±0,07). Ini hanya indikasi bahwa swarm learning stabil dan belajar cepat. Kesimpulan menunggu Paket mahal.
