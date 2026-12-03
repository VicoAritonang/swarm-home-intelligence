# 15 — Spesifikasi Simulator HomeSwarm-Sim v1

Dokumen ini adalah spesifikasi implementasi, menyambung rencana tingkat tinggi di [04](04-simulation-plan.md). Semua angka di sini adalah **default awal yang masuk akal secara fisik**. Angka-angka ini dikalibrasi ulang di Fase 5.

## 1. Prinsip implementasi

- **JAX fungsional** (ADR-008): `EnvState` adalah pytree; `reset(key, params) → (obs, state)`; `step(key, state, actions, params) → (obs, state, reward, done, info)`.
- **Padding + mask:** `MAX_ZONES = 8`, `MAX_DEV_PER_ZONE = 6`, `MAX_OCC = 4`, `MAX_NEIGHBORS = 4`. Rumah kecil memakai mask.
- **Dua tipe parameter:**
  - `EnvParams`: statis per rumah (layout, R/C, perangkat, persona). Disampling oleh generator.
  - `EnvState`: dinamis.
- **Granularitas waktu:** step agen `Δt = 60 s`. Sub-step fisika `6 × 10 s` (Euler eksplisit). Sub-step jaringan 1 detik **opsional** (hanya untuk eksperimen latensi; default: latensi dimodelkan dalam satuan step).
- **Episode:** default 7 hari = 10.080 step. Training memakai jendela rollout 256 step dengan *auto-reset* hanya di akhir episode. Rollout acak di tengah episode menghindari bias "selalu mulai tengah malam".

## 2. House generator

| Parameter | Distribusi default | Catatan |
|---|---|---|
| Template | {tipe36, tipe45, tipe70, apt_studio, apt_2br, real_home_v1} | Bobot sampling dapat diatur PLR |
| Jumlah zona | 3–6 (train), 7–8 (ood) | Termasuk lorong / KM tanpa sensor |
| Luas zona | living 12–25 m², bedroom 9–16, kitchen 6–12, corridor 3–6, bathroom 3–6 | Tinggi plafon 2.7–3.2 m |
| Graf adjacency | Planar; living sebagai hub; probabilitas pintu terbuka antar zona 0.3–0.9 | Dipakai coupling termal dan transisi okupan |
| Jendela per zona | 0–2, luas 0.8–3 m², orientasi {N, E, S, W} | Di khatulistiwa: E/W paling berpengaruh |
| Insulasi | U dinding 1.5–3.0 W/m²K (bata plester), atap 0.8–3.0 | Rumah Indonesia umumnya tanpa insulasi |
| AC | per zona dengan p = 0.4–0.9 (bedroom paling tinggi); 0.5/0.75/1/1.5 PK | 1 PK ≈ 2.6 kW cooling (9000 BTU/h) |
| Lampu | 1–3 per zona, 600–1500 lm, CCT-capable p = 0.7 | — |
| Gorden | per jendela, motorized p = 0.3–1.0 | Non-motorized: posisi tetap (dipilih penghuni) |
| Sensor | sesuai "sensor density" ∈ {sparse, normal, rich} | Uji E15 |

## 3. Model termal (per zona `z`)

```text
C_a,z · dT_a,z/dt = (T_m,z − T_a,z)/R_am,z
                  + (T_out − T_a,z)/R_ao,z
                  + Σ_{j∈N(z)} (T_a,j − T_a,z)/R_zj · door_open_zj
                  + Q_sol,z + Q_int,z − Q_ac,z + Q_fan,z
C_m,z · dT_m,z/dt = (T_a,z − T_m,z)/R_am,z + Q_sol_mass,z
```

| Parameter | Formula / rentang default |
|---|---|
| `C_a` | `k_furn · ρ c_p V`, ρc_p = 1206 J/m³K, k_furn ∈ [3, 8] → zona 12 m² ≈ 120–330 kJ/K |
| `C_m` | 2–15 MJ/K per zona (massa dinding bata/beton) |
| `1/R_ao` | `U_wall A_wall + U_win A_win + ρ c_p V · ACH/3600`, ACH ∈ [0.5, 3] (rumah tropis cenderung bocor) |
| `1/R_am` | `h_in · A_int`, h_in ∈ [3, 8] W/m²K |
| `1/R_zj` | dinding dalam 2–4 W/m²K × luas, ×(1 + 10·door_open) untuk konveksi lewat pintu |
| `Q_sol` | `Σ_win A_win · SHGC · I_vert(orientasi, t) · (1 − τ_c · curtain_closed)`; SHGC ∈ [0.5, 0.8], efektivitas gorden τ_c ∈ [0.4, 0.8] |
| `Q_int` | orang 70–100 W sensible (tidur 60), appliance dari bank profil, lampu 90% daya → panas |
| `Q_ac` | `cap(T_out, T_a) · u_comp`; cap turun ~1.5%/°C di atas T_out 35 °C. Non-inverter: `u_comp ∈ {0, 1}` dengan termostat internal hysteresis ±0.5 °C di sekitar setpoint. Inverter: `u_comp ∈ [0.3, 1]` kontinu (P-control ke setpoint) |
| `P_el,ac` | `Q_ac / COP(T_out, T_a)`, COP = COP_nom · (1 − 0.025 · (T_out − 35)) · (1 − 0.015 · (27 − T_a)), clip [1.8, 5] |
| Kelembapan | Model 1-state: `dW/dt` = infiltrasi + sumber laten (orang 40–60 W, masak, mandi) − dehumidifikasi AC (fraksi laten 0.2–0.35 dari Q_ac) → RH dari (T, W) |
| `I_vert` | Dari GHI EPW/ERA5 via dekomposisi Erbs + transposisi isotropik (posisi matahari dari lat/lon dan waktu) |

**Stabilitas:** τ_min = C_a / Σ(1/R) ≈ 200–600 s, sehingga sub-step 10 s aman. Uji otomatis harus memastikan `dt_sub < 0.2 · τ_min` untuk setiap rumah yang dibangkitkan.

## 4. Model cahaya

```text
lux_day,z  = Σ_win k_dl · I_vert,win · A_win / A_floor,z · (1 − τ_c,lux · curtain) ; k_dl ≈ 50–120 lux per W/m² · m²/m²
lux_lamp,z = Σ_l lm_l · bri_l · UF / A_floor,z ; UF ∈ [0.4, 0.6]
lux_z      = lux_day,z + lux_lamp,z + N(0, (0.05·lux)²)
```

| Aktivitas | Target lux | Toleransi (faktor) | CCT preferensi |
|---|---|---|---|
| work_study | 300 | ×[0.7, 1.6] | 4000–6000 K (siang) |
| cook | 250 | ×[0.7, 1.6] | 4000 K |
| eat | 150 | ×[0.6, 1.8] | 2700–4000 K |
| relax_tv | 80 | ×[0.5, 2.0] | 2700 K (malam) |
| hygiene/toilet | 150 | ×[0.6, 2.0] | — |
| enter_leave / lewat | 80 | ×[0.5, 3.0] | — |
| sleep | 0–3 | maks 5 lux | — |

Visual discomfort per menit: `vd = |log(lux/target)| − log(tol)` jika di luar toleransi, selain itu 0. Hanya dihitung saat okupansi. Untuk tidur: `max(0, lux − 5)/5`.

## 5. Model penghuni dan pengguna

### 5.1 Semi-Markov aktivitas
- State penghuni: `(activity, zone, remaining_duration, comfort_state)`.
- Durasi ~ LogNormal(μ_a,h, σ_a,h) per aktivitas × bucket jam (6 bucket), di-fit dari CASAS/ARAS ([13](13-data-catalog.md) §2.3).
- Transisi `P(a' | a, hour_bucket, persona)` dengan Dirichlet smoothing.
- Zona tujuan ditentukan oleh aktivitas (`cook → kitchen`) + jalur di graf (lewat lorong 10–30 detik, sehingga memicu PIR lorong untuk uji antisipasi).

### 5.2 Persona
| Persona | Jadwal inti | Proporsi default |
|---|---|---|
| office | Keluar 07.00–08.00, pulang 17.00–19.00 | 0.35 |
| wfh | Di rumah, work_study 09–17 di bedroom/living | 0.2 |
| student | Kuliah tidak teratur, tidur larut | 0.15 |
| elderly | Banyak di rumah, tidur awal, sensitif dingin | 0.15 |
| family_kid | 2 dewasa + anak, jadwal sekolah | 0.15 |

Variasi harian: offset jadwal ~ N(0, 20 menit), probabilitas hari libur, event acak (tamu, pulang cepat).

### 5.3 Preferensi tersembunyi dan model override
| Parameter | Distribusi |
|---|---|
| `T_pref` | N(25.5, 1.0²) °C, clip [23, 28] (selaras rentang SNI "nyaman optimal" 22.8–25.8 dan budaya kipas) |
| Band toleransi | U[0.8, 2.0] °C |
| `lux_mult` | LogNormal(0, 0.3) |
| Sensitivitas biaya | U[0, 1] (memengaruhi override "terlalu boros") |
| `β` override | U[1.5, 4] |
| Reaction time | Exp(mean 3 menit) |
| Override "noise" | 0.5–2% per jam saat di zona |

Probabilitas override per menit: `p = σ(β · (discomfort − tol)) · p_max`, dengan p_max = 0.2. Saat override, penghuni menetapkan nilai ≈ preferensinya + N(0, 0.5²). Nilai override dikunci selama `hold_time` (shield).

## 6. Observasi dan aksi (konkret)

### 6.1 Observasi Room Agent (entity-based)
| Token entitas | Fitur (dim) |
|---|---|
| `global` (1) | sin/cos jam (2), sin/cos hari (2), weekend (1), tarif (1), shadow price (1), T_out (1), GHI (1), forecast T_out +1h (1), forecast GHI +1h (1), vektor bobot preferensi `w` (6) = **18** |
| `self_zone` (1) | T (1), RH (1), lux (1), presence_p (1), n_est (4), act_p (10), occ forecast 15/30/60 (3), comfort_debt (1), T_pref_est (1), lux_target_est (1), menit sejak override (1), mode (5) = **30** |
| `neighbor_zone` (≤4) | presence_p (1), next_zone_p ke saya (1), T (1), comfort_debt (1), intent ringkas (2), staleness map (1) = **7** |
| `device` (≤6) | one-hot kelas (6), state ternormalisasi (4), available (1), menit sejak switch (1), daya (1) = **13** |
| `messages` (≤4, E5) | 8 float dari tetangga |
| `action_mask` | per head |

Total maksimum ≈ 18 + 30 + 4·7 + 6·13 + 32 ≈ **186** float (dipadding dan dimask).

### 6.2 Aksi
Factored head per device slot (6 slot × maksimal 21 opsi), dengan mask untuk kelas perangkat:
- `lamp`: 6 brightness × 3 CCT + `no-op` = 19
- `curtain`: 5 posisi + `no-op` = 6
- `ac`: off + (7 setpoint × 3 fan) + `no-op` = 23 (dibatasi 21 dengan menggabungkan fan untuk setpoint ekstrem, atau 2 head terpisah: power/setpoint dan fan)
- `fan/plug`: off/on/no-op = 3

### 6.3 Energy Agent
- Obs: forecast beban 24 jam (96), tarif 24 jam (96, dipool menjadi 24), daya saat ini, comfort debt agregat, antrian deferrable (≤3 × 4 fitur), SoC (opsional).
- Aksi: `price_level ∈ {0..6}`, start/hold per deferrable (≤ 3 head biner), battery {charge, idle, discharge} (opsional).

### 6.4 State global (critic)
Gabungan semua token zona tanpa noise + ground truth posisi/aktivitas/preferensi penghuni + state termal massa. Fitur hidden ini **hanya** tersedia untuk critic.

## 7. Reward (implementasi)

```python
# per zona z, per step (1 menit); semua ternormalisasi ke ~O(1)
occ      = n_people_true[z] > 0
td       = occ * relu(abs(T[z] - T_pref_occ[z]) - band_occ[z])          # °C·menit
vd       = occ * visual_discomfort(lux[z], target(activity), tol)
energy   = (P_ac[z] + P_lamp[z] + P_fan[z]) * dt_h                      # kWh
cost     = energy * price_or_shadow_price
switches = n_actuator_changes[z]
override = n_overrides[z]
antic    = arrivals[z] * (td_at_arrival[z] == 0) * (vd_at_arrival[z] == 0)

r_local[z] = -(w_th*td + w_vis*vd + w_e*cost/cost_scale + w_sw*switches + w_ov*override) + w_ant*antic
r_team     = -w_peak * relu(P_total - P_cap)/P_cap
R[z]       = alpha*r_local[z] + (1-alpha)*mean(r_local) + r_team
cost_c[z]  = td   # untuk Lagrangian: E[cost_c] <= eps_th
```

Bobot default (titik awal, di-tune di E3/HPO): `w_th = 1.0, w_vis = 0.5, w_e = 1.0, w_sw = 0.02, w_ov = 2.0, w_ant = 0.5, w_peak = 1.0, α = 0.5`.

> **Penting:** reward training ≠ metrik evaluasi. Evaluasi memakai **KPI tetap** (HomeScore, [16](16-experiment-setup.md) §2) agar shaping tidak "mengakali" perbandingan.

## 8. Sensor, jaringan, dan fault (parameter default)

| Komponen | Parameter | Default | Rentang DR |
|---|---|---|---|
| PIR | p_detect gerak | 0.95 | [0.85, 0.99] |
| PIR | p_detect diam (>2 menit) | 0.1 | [0, 0.3] |
| mmWave | p_detect diam | 0.9 | [0.75, 0.98] |
| mmWave | false positive/menit (kipas/gorden bergerak) | 0.01 | [0, 0.05] |
| Suhu | σ noise / drift | 0.2 °C / 0.1 °C per minggu | [0.1, 0.4] |
| Lux | noise multiplikatif | 5% | [2, 10]% |
| Latensi pesan | LogNormal median / p99 | 20 ms / 300 ms | median [5, 100] |
| Packet loss | p | 0.02 | [0, 0.3] (E8) |
| Bandwidth | byte/agen/step | 512 | {0, 64, 256, 1024} (E5) |
| Node crash | Poisson/hari per peer | 0.05 | [0, 1] |
| Waktu deteksi + takeover | — | 3 s + 2 s | [1, 30] s |
| Delay aktuator Tuya | U | [0.1, 0.8] s | — |
| Gagal perintah | p | 0.02 | [0, 0.1] |
| AC desync (remote fisik) | event/hari | 0.3 | [0, 2] |

**Penempatan agen pada node (sim):** `placement[z] ∈ {peer_A, peer_B, peer_C}` dihitung dengan HRW yang sama seperti runtime. Saat peer mati, agen di peer tersebut menghasilkan `no-op` (perangkat mempertahankan state) sampai takeover. Varian "terpusat": semua agen di satu peer, tanpa takeover.

**Home Field Map di sim:** diimplementasikan dengan kode `core/field_map.py` yang **sama**, dalam versi JAX-compatible. Fallback: map sim diimplementasikan sebagai array `[zones, fields]` + timestamp + confidence; kode CRDT Python dipakai untuk HIL. Kesetaraan semantik keduanya diuji dengan test.

## 9. Seeding dan split

```text
master_seed
 ├─ house_seed[i]        i ∈ train: 0..999, val: 10000..10099, test_iid: 20000..20099, test_ood: 30000..30099
 ├─ occupant_seed[i,k]
 ├─ weather_offset[i]    (tahun ERA5 & kota berbeda per split; test pakai tahun yang tidak dipakai train)
 └─ fault_seed[i]
```
- Train dan test **tidak berbagi** kombinasi (tahun cuaca, kota) maupun seed rumah.
- `test_ood`: 7–8 zona, persona campuran yang tidak ada di train (misalnya "shift malam"), dan kota/iklim lain (Bandung lebih sejuk).

## 10. Curriculum: Prioritized Level Replay (PLR)

- Level = `house_seed` (+ persona + cuaca).
- Skor level = *positive value loss* (proxy regret) rata-rata pada rollout terakhir.
- Sampling: campuran 50% level baru acak + 50% replay level berskor tinggi (rank-based, temperatur 0.3), dengan *staleness bonus*.
- Curriculum kasar tambahan: minggu 1 training hanya 2–3 zona, tanpa fault, lalu dibuka bertahap.
- Bandingkan: DR uniform vs PLR (E20).

## 11. Skenario sebagai config

```yaml
# configs/sim/scenario/sc05_peer_crash.yaml (rencana)
name: SC-05
house: real_home_v1
days: 2
occupants: {personas: [office, office]}
faults:
  scheduled:
    - {type: node_crash, node: peer_B, start: "D1T19:00", duration_min: 120}
eval:
  metrics: [HomeScore, TDH, VDH, Override, Failover_s, Δperf_fault]
```

## 12. Target performa dan verifikasi

| Item | Target |
|---|---|
| Throughput (GPU kelas RTX 3060/T4, 1024 rumah × 6 agen) | ≥ 1M agen-step/detik |
| Throughput CPU (laptop, 64 rumah) | ≥ 20k agen-step/detik |
| Memori GPU | ≤ 6 GB untuk 1024 rumah |
| Determinisme | Bit-exact di CPU untuk seed sama; di GPU toleransi 1e-5 |

Tes otomatis (pytest + hypothesis): energy balance, free-floating decay, stabilitas dt, invariansi padding (rumah 3 zona dengan padding 8 = rumah 3 zona tanpa padding), action mask dihormati, reward 0 saat rumah kosong dan perangkat mati, serta statistik okupansi vs data (KS-test).

## 13. Visualisasi
- `render(state)` menghasilkan denah 2D (matplotlib/PIL): warna zona = suhu, ikon = penghuni, lingkaran = presence_p, bar = lux. Bisa diekspor ke GIF untuk README.
- Dashboard web yang sama dipakai untuk HIL dan rumah nyata (sumber data berbeda, tampilan sama).

## 14. Versi
`homeswarm-sim` mengikuti semver. Setiap perubahan fisika/reward menaikkan minor version. Hasil eksperimen selalu mencantumkan versi sim.
