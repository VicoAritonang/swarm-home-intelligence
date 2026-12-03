# 22 — Desain ML & Simulator TowerSwarm

Kode: `homeswarm/tower/` (sim, agen, baseline, learner), `scripts/tower/` (eksperimen). Hasil: [docs/23](23-tower-results.md) dan `reports/TOWER_RESULTS.md`.

## 1. TowerSwarm-Sim (JAX)

| Aspek | Desain | File |
|---|---|---|
| Langkah | 5 menit (288/hari), episode train 2 hari, eval 7 hari | `env.py` |
| Slot | 256 zona ter-padding: 0–199 unit, 200–254 publik, 255 = agen plant → batch gedung heterogen bisa di-`vmap` | `spec.py` |
| Termal | 2R2C per zona (udara + massa), 10 sub-langkah 30 s, kopling antar-zona lewat **edge list** (dinding unit, pintu koridor, pelat lantai), basement terkopel ke tanah 28 °C. Kurva kapasitas/COP AC dan psikrometri dipakai ulang dari HomeSwarm-Sim | `env.py`, `sim/thermal.py` |
| Matahari & cuaca | ERA5 per jam (Jakarta/Surabaya train, Denpasar val, 2023 test, Bandung OOD), iradiansi fasad N/E/S/W | `sim/weather.py`, `sim/solar.py` |
| Penghuni | 4 slot per unit, 9 state (rumah, tidur, pergi, gym, kolam, co-working, musholla, kids, lobi). Laju per jam per persona dan hari kerja/akhir pekan dengan pola *hub-and-spoke* (setiap perjalanan dari/ke unit). Musholla memuncak di waktu sholat; kurir memuncak saat makan siang/malam | `building_gen.resident_tables`, `env._residents` |
| Arus manusia | Perjalanan menghasilkan menit-orang transit di koridor, lift lobby, lobi atau basement (pemilik mobil). Acara aula mendatangkan tamu dari luar | `env.step §2` |
| Lift | Antrean ala M/M/c: waktu putar 50 + 4·lantai detik, ±3 penumpang per putaran, kabin aktif 2/3/4. Menghasilkan waktu tunggu dan energi (standby + per perjalanan) | `env.step §2` |
| AC unit | Model perilaku penghuni: menyala jika suhu > preferensi + toleransi; mati saat dingin; **15% penghuni meninggalkan AC menyala saat pergi**; AC malam. Agen opt-in memodifikasi lewat 6 mode fleksibilitas | `env.step §3` |
| Pencahayaan | Model cakupan presence: λ kedatangan = orang/durasi tinggal, cakupan = 1 − exp(−λ(tinggal + hold)), standby 10% di jalur evakuasi, PIR meleset untuk orang diam, daylight dari fasad | `env.step §5` |
| Udara | Neraca massa CO₂ (5,2 mL/s per orang × met/1,2) dan CO basement (emisi per pergerakan mobil), solusi eksak per langkah; ventilasi menambah beban termal & laten | `env.step §6` |
| Plant | PV (suhu sel), BESS (η 0,95, SoC 10–95%), tangki atas (konsumsi 150 L/orang/hari, profil pagi/sore), pompa transfer, kolam 8 jam/hari, EV (kedatangan ~19.00, keberangkatan ~07.30, 5–15 kWh), lift, beban dasar | `env.step §10` |
| Kenyamanan | **ComfortNet** (§4.1) → P(tidak puas) per zona, dipersonalisasi untuk unit; orang tidur memakai met 0,9/clo 0,9 | `comfort.py` |
| Kerusakan | 5 jenis (docs/21 §7), dimulai acak dengan ramp 6–48 jam, label ground truth untuk FDD | `building_gen`, `env._sev` |
| Desentralisasi | 8 node edge per gedung; jadwal crash node → agen node tersebut memakai fallback smart-RBC; peta bangunan dengan paket hilang (2%) dan umur data | `env.step §0, §12` |
| Throughput | **±240k agent-step/s** (8 gedung paralel, CPU Ryzen 7 8845HS) | |

## 2. Agen, observasi, aksi

**Satu policy bersama** untuk semua agen. Observasi 71 dimensi (`env.get_obs`):

| Blok | Dim | Isi |
|---|---|---|
| Global | 22 | jam (sin/cos), akhir pekan, T/GHI/RH luar + forecast 1 & 3 jam, harga relatif, flag WBP, waktu menuju WBP, beban/kontrak, PV, SoC, tangki, **sinyal fleksibilitas**, kebutuhan EV, progres kolam, lift aktif, puncak hari ini |
| Tipe agen | 12 | one-hot (unit, koridor, lift lobby, lobi, gym, aula, co-working, kids, musholla, kantor, basement, plant) |
| Lokal | 21 | suhu terukur (bisa drift), RH, CO₂, CO, lux/target, orang terdeteksi, presence, forecast habit +30 menit, acara aktif/segera/jumlah tamu (aula), P(tidak puas) terestimasi, luas, punya AC, lantai, status AC/setpoint/lampu/ventilasi, kedatangan lift di lantai, menit sejak switch |
| Unit | 6 | penghuni terjaga/tidur, niat AC penghuni, setpoint penghuni, hold override, menit unit kosong (hanya jika unit punya sensor) |
| Plant | 6 | EV terhubung, slack keberangkatan, sisa jam kolam, perjalanan lift, forecast PV, suhu rata-rata harian |
| Tetangga (peta) | 4 | rata-rata suhu & orang tetangga dari peta (bobot e^(−umur/12)), keramaian lift lobby lantai, rata-rata P(tidak puas) gedung |

**Aksi**: 5 head × 7 opsi, dengan masker per tipe agen. Masker sekaligus berfungsi sebagai **safety shield**: aksi yang dilarang diproyeksikan ke opsi aman pertama.

| Agen | Head 0 | Head 1 | Head 2 | Head 3 | Head 4 |
|---|---|---|---|---|---|
| Zona publik | AC off / 23…28 °C | lampu: off, standby, presence 1 mnt, presence 5 mnt, 50%, 100% | ventilasi rendah/sedang/tinggi | – | – |
| Unit opt-in | ikut, relaks +1, relaks +2, pre-cool −1, matikan-jika-kosong, nyalakan-sebelum-pulang | – | – | – | – |
| Plant | BESS 0/+50/+100/−50/−100% | pompa transfer 0/1/2 × kolam on/off | EV 0/25/50/75/100% | sinyal fleksibilitas 0/1/2 | lift aktif 2/3/4 |

**Shield** (tidak bisa dilanggar policy): jalur evakuasi tidak boleh gelap; CO > 30 ppm → ventilasi maksimum; tangki < 20% → minimal satu pompa, > 97% → pompa mati; kolam wajib menyala bila sisa waktu tidak cukup untuk 8 jam; EV dipaksa penuh bila tidak akan terisi sebelum berangkat; SoC 12–95%; aksi pada unit diblokir selama 2 jam setelah override; mode unit hanya valid pada kondisi yang masuk akal.

## 3. Learner: MF-MAPPO (lihat juga Hive, [docs/24](24-tower-swarm.md))

- Actor MLP 71 → 256 → 256 → 35 logit (LayerNorm, init ortogonal), ±95k parameter. Dapat dijalankan ulang 1:1 di NumPy pada node edge (pola `policy_np.py`).
- **Critic mean-field**: obs sendiri ⊕ 16 agregat gedung (beban/kontrak, laju biaya, total orang, rata-rata ketidakpuasan sebenarnya, orang di CO₂ > 1000, harga, SoC, tangki, EV, kolam, WBP, waktu, puncak). Varian IPPO: critic hanya obs lokal.
- **Normalisasi advantage per tipe agen** (skala reward lobi ±10× studio).
- Hanya slot agen aktif yang diproses (gather ≤160 per gedung) → ±15k agent-step/s end-to-end saat training.
- PPO: γ = 0,98 (horizon ±4 jam, cukup untuk pre-cooling sebelum WBP), λ = 0,95, clip 0,2, 4 epoch × 4 minibatch, lr 3e-4, entropi 0,01 → 0,002. Gedung baru setiap episode (domain randomization) dari split train.
- Validasi berkala: policy greedy pada 8 gedung val × 2 hari dibandingkan smart-RBC; checkpoint dengan return val terbaik disimpan.

## 4. Model supervised & federated

### 4.1 T1 — ComfortNet (data nyata)

- Data: ASHRAE Global Thermal Comfort DB II v2.1 (109.033 vote; 393 bangunan multifamily; banyak iklim tropis). Split **per gedung** 70/15/15, terstratifikasi tropis × residensial.
- Fitur (semua bisa diukur atau diinferensi gedung): suhu udara, RH, kecepatan udara, met (dari tipe zona), clo, suhu luar, mode pendinginan (AC/NV/mixed), residensial. Imputasi default dicatat di skrip.
- Model: MLP 8→64→64→(7 kelas TSV + 3 kelas preferensi), ±5k parameter. P(tidak puas) = P(|TSV| ≥ 2).
- Varian: terpusat, **FedAvg** (klien = 276 gedung dengan ≥20 vote, 25% per ronde, 60 ronde), local-only, dibandingkan **PMV/PPD** (ISO 7730).
- Pemakaian di sim: kurva berbentuk U. Untuk unit, kurva digeser sebesar (t_pref − T_opt) supaya penghuni dengan preferensi 24 °C paling nyaman di 24 °C (prior populasi + offset personal).

### 4.2 T2 — CrowdCast

- Prediksi jumlah orang zona publik +30/+60 menit dari 1 jam riwayat hitungan terukur, waktu, akhir pekan, tipe zona, dan kalender aula. MLP 29→96→96→2 (target log1p).
- Baseline: persistence, habit per jam (baseline M4 yang ada di obs). Varian terpusat vs FedAvg (klien = gedung).

### 4.3 T3 — FDD (fault detection & diagnosis)

- Telemetri BMS per zona publik per 5 menit: suhu terukur, setpoint, status/daya AC per kapasitas, mode/daya/perintah lampu, lux relatif, ventilasi, CO₂, orang, cuaca, ditambah dua kanal fisik (error suhu terhadap setpoint, selisih daya lampu terhadap perintah).
- 1D-CNN pada jendela 6 jam (72 langkah), ±14k parameter (muat di ESP32-S3 setelah int8).
- **Aturan alarm terkalibrasi**: P(rusak) > τ selama k langkah berturut-turut. (τ, k) dipilih di gedung train untuk ≤0,1 alarm palsu per zona-hari. Akurasi window yang tinggi tidak ada artinya bila teknisi dibanjiri alarm palsu.
- Varian: terpusat, FedAvg (klien = gedung), local-only.

### 4.4 T4 — Nilai operasional FDD (ET4)

Simulasi berpasangan (gedung & seed sama, dengan dan tanpa kerusakan) mengukur dampak harian tiap jenis kerusakan (rupiah energi + ketidakpuasan). Dampak ini dikombinasikan dengan delay deteksi:

- **FDD**: delay terukur (ET3) + 8 jam respons teknisi.
- **Reaktif**: lampu mati ±1 hari (terlihat); AC melemah ±5 hari (sampai keluhan menumpuk); drift sensor dan damper macet ±15 hari (sampai perawatan bulanan).

## 5. Objektif termoneter & KPI

Reward agen = −(rupiah-ekuivalen)/1000 per langkah:

| Komponen | Harga (asumsi terbuka, `spec.LAMBDA`) |
|---|---|
| Energi | tarif TOU aktual (LWBP / K·LWBP) atas daya grid bersih (setelah PV & BESS) |
| Jam-orang tidak puas (ComfortNet) | Rp 6.000 |
| Jam-orang CO₂ > 1000 ppm | Rp 2.500 |
| Jam-orang kurang cahaya (< 70% target) | Rp 4.000 |
| Override penghuni | Rp 4.000 |
| Switch peralatan | Rp 150 |
| Jam-orang menunggu lift | Rp 8.000 |
| kWh EV tidak terpenuhi saat berangkat | Rp 4.000 |
| Jam filtrasi kolam yang kurang | Rp 20.000 |
| Tangki < 15% (per langkah) | Rp 50.000 |
| kW di atas daya kontrak (per langkah) | Rp 400 |
| Throughput BESS (degradasi) | Rp 250/kWh |

- Atribusi: zona publik menanggung energi + kualitas layanan zonanya. Unit opt-in menanggung energi AC unit + ketidakpuasan + override. Plant menanggung biaya bersih grid dikurangi beban yang dikendalikan zona, ditambah lift/EV/kolam/tangki/BESS. Penalti melewati kontrak dibagi rata ke semua agen.
- Campuran: r = 0,8·lokal + 0,2·rata-rata tim + bagian penalti puncak.
- **KPI** (`runner.kpis`): Biaya/hari, kWh/hari, puncak kW, jam-orang tidak puas, % tidak puas, IAQ, visual, override, tunggu lift, EV tidak terpenuhi, switch, kolam, tangki rendah, rincian energi per subsistem (AC unit, AC publik, lampu, fan, EV, pompa, lift, **AC menyala di unit kosong**).
- **Metrik utama**: total termoneter relatif ke smart-RBC (IQM + bootstrap CI, P(lebih baik) per gedung). **TowerScore** (rata-rata rasio 6 KPI vs referensi) dilaporkan sebagai metrik sekunder. Rasio TowerScore bisa meledak saat KPI referensi mendekati nol, jadi metrik ini tidak dipakai untuk memilih model.

## 6. Registri eksperimen

| ID | Pertanyaan | Setup | Kriteria |
|---|---|---|---|
| ET0 | Seberapa boros operasi saat ini? | BMS-Schedule vs smart-RBC vs noop, 32 gedung test × 7 hari | smart-RBC < BMS pada total termoneter |
| ET1 | Kenyamanan dari data nyata > PMV? FL > lokal? | §4.1, test = gedung unseen | AUC ComfortNet > PMV; FedAvg ≥ 0,95 × terpusat; FedAvg ≫ lokal |
| ET2 | RQ-T1: MF-MAPPO vs smart-RBC | 40M agent-step, 32 gedung test × 7 hari, + IPPO (ablasi critic) | IQM total termoneter relatif < 1 dengan CI < 1 |
| ET3 | FDD | §4.3 | deteksi ≥ 80% dengan ≤ 0,1 alarm palsu/zona-hari |
| ET4 | Nilai rupiah FDD | §4.4 | |
| ET5 | CrowdCast | §4.2 | MAE < persistence & habit |
| ET6 | Ketahanan | crash 1 node edge selama 1 hari; gossip loss 30% | degradasi ≤ 5% |
| ET7 | Atribusi tuas | learner dengan plant/unit dibekukan ke smart-RBC | — |
| ET8 | Sensitivitas asumsi | K, opt-in, PV, gelombang panas, koridor tanpa AC; harga kenyamanan/override/IAQ/lift ×0,5–4 | learner tetap < smart-RBC |
| ET9 | Swarm (Hive) | spesies + pesan vs datar; desentralisasi penuh vs bersama; ablasi pesan & gossip; 3 seed | docs/24 §6 |

## 7. Batasan yang diketahui (jujur)

- Okupansi, kerusakan, dan perilaku AC penghuni berasal dari **model generatif yang dirancang sendiri** (dikalibrasi kasar ke pola umum, persona HomeSwarm/CASAS). CrowdCast dan FDD mempelajari pola sim ini. Angkanya harus dilatih ulang dari data pilot (Fase T1).
- Harga komponen non-energi (§5) adalah **asumsi**. Peringkat policy bisa berubah bila harga berubah, sehingga KPI fisik selalu dilaporkan.
- Lift adalah model antrean agregat, bukan simulasi kabin per detik. Destination dispatch per penumpang termasuk pekerjaan berikutnya.
- Satu zona per unit (tidak ada kamar terpisah); AC unit diasumsikan mendinginkan seluruh unit.
- ComfortNet: data lapangan multifamily tropis di database sedikit (subset uji ±175 vote), dan banyak fitur diimputasi.

## 8. Reproduksi

```bash
python scripts/tower/train_comfortnet.py                 # ET1 → data/processed/comfortnet.npz
python scripts/tower/run_eval.py --eid et0               # baseline
python scripts/tower/train_marl.py --variant mfmappo --seed 0 --steps 40e6
python scripts/tower/train_marl.py --variant ippo --seed 0 --steps 40e6
python scripts/tower/run_eval.py --eid et2 --policies bms_schedule smart_rbc ckpt:reports/raw/tower/train/mfmappo_s0/best.npz
python scripts/tower/collect_telemetry.py --split train --buildings 32 --days 4
python scripts/tower/collect_telemetry.py --split test_iid --buildings 16 --days 4
python scripts/tower/train_fdd.py && python scripts/tower/run_ops_value.py   # ET3, ET4
python scripts/tower/train_crowdcast.py                  # ET5
python scripts/tower/run_robustness.py                   # ET6
python scripts/tower/make_report.py                      # → reports/TOWER_RESULTS.md
```

## 9. Pekerjaan berikutnya (diusulkan)

1. **Neural twin + MPC** (W11): GNN dinamika pada graf gedung, dilatih dari telemetri; MPC CEM 2–4 jam; dibandingkan dengan MF-MAPPO.
2. **CrowdCast di dalam loop**: ganti fitur habit di obs dengan forecast CrowdCast (perlu inferensi di JAX).
3. **Kredit fleksibilitas & keadilan**: distribusi penghematan ke penghuni opt-in, dengan batasan keadilan (unit yang paling sering di-relaks mendapat kredit lebih).
4. **LLM Building Copilot** (W12) di atas peta, KPI, dan work order.
5. **Simulasi lift per detik** + destination dispatch RL.
6. **Kalibrasi pilot**: logging pasif satu gedung → sysid twin per zona (pola `twin/sysid.py`).
