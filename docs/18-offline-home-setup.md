# 18 — Setup Offline untuk PC Rumah (Windows)

Dokumen ini menjelaskan cara memindahkan HomeSwarm ke PC rumah **tanpa internet**: semua resource diunduh di tempat yang internetnya bagus, proyek di-zip, lalu di rumah cukup menjalankan satu installer. Mesin smart device tetap berjalan sebagai container Docker seperti sebelumnya (docs/17 §3).

## 1. Alur singkat

| Di mana | Langkah | Perintah |
|---|---|---|
| PC dengan internet | Unduh semua ke `offline\` (+ dataset roadmap ke `data\raw\`) | `powershell -ExecutionPolicy Bypass -File scripts\windows\prepare-offline.ps1` |
| PC dengan internet | Zip proyek tanpa `.venv`/cache | `powershell -ExecutionPolicy Bypass -File scripts\windows\pack.ps1` → `..\homeswarm-offline.zip` |
| PC rumah | Ekstrak ke path **pendek** (batas 260 karakter Windows) | `tar -xf homeswarm-offline.zip -C C:\` |
| PC rumah | Install (UAC + mungkin 1× restart, lalu jalankan lagi) | `C:\decentralized-ml\INSTALL.cmd` (atau `INSTALL.cmd -WithExtras`) |
| PC rumah | Jalankan | `.\hs.ps1 help`, `.\hs.ps1 sandbox-up`, `.\hs.ps1 e1`, ... |

**Alternatif lewat git (internet cukup untuk ±1 GB unduhan):** `git clone https://github.com/VicoAritonang/swarm-home-intelligence.git C:\swarm-home-intelligence`, lalu `INSTALL.cmd`. Tanpa folder `offline\`, installer masuk mode online. Ia memasang uv kalau belum ada, Python 3.12 (`requirements\python-version.txt`), paket dengan pin yang sama persis dengan bundle (`requirements\win-cpu.lock.txt`, torch dari index CPU), dan VC++ runtime kalau belum terpasang. WSL/Docker Desktop dan image sandbox **tidak** dipasang: training, eval, dan Lab tidak membutuhkannya, sedangkan `.\hs.ps1 sandbox-up` membangun image dari Dockerfile setelah Docker Desktop dipasang manual. `prepare-offline.ps1` memperbarui file di `requirements\` setiap kali membuat lock baru.

`prepare-offline.ps1` dan `INSTALL.cmd` aman dijalankan ulang. File yang sudah selesai dilewati, download parsial dilanjutkan (*resume*), dan installer melanjutkan dari langkah terakhir setelah restart.

## 2. Isi bundle

| Path | Isi | Dipakai oleh |
|---|---|---|
| `offline\tools\uv.exe` | uv (manajer Python + paket) | installer |
| `offline\python\<tag>\cpython-3.12.*.tar.gz` | CPython 3.12 (python-build-standalone), disajikan ke uv sebagai *mirror* `file://` | `.venv` |
| `offline\wheels\` + `requirements.lock.txt` | Semua wheel `win_amd64`/cp312. Pin diambil dari `uv pip freeze` `.venv` yang menghasilkan RESULTS.md. torch versi CPU. | `.venv` |
| `offline\requirements.extra.lock.txt` | Paket roadmap: CityLearn (E14b), DEHB (HPO), onnx/onnxscript/onnxruntime (ekspor TinyML) | `INSTALL.cmd -WithExtras` |
| `offline\docker\homeswarm-images.tar` | `homeswarm-runtime`, `homeswarm-sim`, base `*-deps`, `eclipse-mosquitto:2`, `python:3.12-slim` | sandbox |
| `offline\installers\` | Docker Desktop, WSL (msi), VC++ runtime | installer |
| `offline\roadmap\energyplus\` | EnergyPlus (zip portable) | L2 co-sim (docs/04) |
| `offline\roadmap\llm\` | llama.cpp build **Vulkan** + model GGUF Q4 (Qwen3.5-2B, Gemma-4-E2B) | M11 goal translator |
| `data\raw\epw\` | EPW TMYx 2011–2025: Jakarta, Surabaya, Bandung, Denpasar | L2 EnergyPlus |
| `data\raw\esc50\` | ESC-50 (CC BY-NC 3.0) | M3 sound event |
| `data\raw\citylearn\CityLearn-<v>\data\` | Dataset + misc CityLearn sesuai versi paketnya | E14b (`CITYLEARN_OFFLINE=1`, di-set oleh `hs.ps1`) |
| `offline\SHA256SUMS.txt`, `BUNDLE.json` | Checksum (diverifikasi installer) dan versi yang terunduh | installer, `hs.ps1 status` |

Data yang sudah ada sebelumnya (CASAS, ERA5, `data\processed`, checkpoint di `reports\raw`) ikut ter-zip apa adanya.

**Tidak dibundel:** UK-DALE/REFIT (>6 GB, lihat `scripts/data/download_others.py`), ARAS (harus request ke pemilik dataset), ESP-IDF (belum ada hardware ESP32), dan hook `pre-commit` (mengunduh dari GitHub saat pertama dijalankan, sehingga `ruff`/`mypy` dijalankan lewat `.\hs.ps1 lint`).

## 3. Hardware rumah: apa yang dipakai untuk apa

PC rumah: **Ryzen 7 5700G (8 core/16 thread) + RX 6700 XT 12 GB + RAM 16 GB.**

| Beban | Jalan di | Alasan |
|---|---|---|
| Training MARL (JAX), sim, eval | **CPU** | JAX di Windows hanya punya backend CPU. ROCm di WSL tidak mendukung RX 6700 XT (gfx1031), dan AMD menyatakan JAX belum divalidasi di WSL. Docker Desktop juga tidak meneruskan GPU AMD ke container. |
| Persepsi/FL (PyTorch, model 13k–40k parameter) | CPU | Model sangat kecil, overhead GPU lebih besar dari manfaatnya |
| LLM M11 (llama.cpp) | **GPU via Vulkan** | Satu-satunya jalur GPU yang jalan di Windows untuk kartu ini: `.\hs.ps1 llm` |
| Sandbox 22 container | Docker Desktop (WSL 2) | Total `mem_limit` ±2.5 GB + world JAX ±1 GB |

Konsekuensinya, budget training **tidak** otomatis naik di rumah. 5700G punya 8 core, sedangkan run sebelumnya memakai 16 core (docs/17 §1). Jadi E1 akan berjalan kira-kira sama cepat atau lebih lambat. Prioritas #1 di RESULTS.md (≥50M step di GPU) tetap butuh jalur GPU tersendiri. Pilihan realistisnya adalah dual-boot Ubuntu + ROCm dengan `HSA_OVERRIDE_GFX_VERSION=10.3.0` (gfx1031 tidak didukung resmi), dan itu di luar bundle ini.

RAM 16 GB: Docker Desktop memakai maksimal 50 % RAM (8 GB) secara default. Jangan menjalankan `e1 -Jobs 3` bersamaan dengan sandbox. Kalau Task Manager menunjukkan RAM penuh, turunkan ke `-Jobs 2` atau `-Jobs 1`.

## 4. Perintah (`hs.ps1`, padanan Makefile)

| Makefile | Windows |
|---|---|
| `make setup` | `INSTALL.cmd` / `.\hs.ps1 setup` |
| `make test` / `lint` / `bench` | `.\hs.ps1 test [-Slow]` / `lint` / `bench --houses 16` |
| `make e0` … `e13`, `twin`, `report` | `.\hs.ps1 e0` … `e13`, `twin`, `report` |
| `bash scripts/run_e1.sh 8000000` + eval | `.\hs.ps1 e1 -Steps 8000000 -Jobs 3` |
| `python scripts/train.py agent=mappo seed=0` | `.\hs.ps1 train agent=mappo seed=0` |
| `bash scripts/sandbox/up.sh --speed 30 --ckpt …` | `.\hs.ps1 sandbox-up -Speed 30 -Ckpt reports/raw/train/mappo_s0/checkpoint.npz` |
| `make sandbox-down` / `chaos` | `.\hs.ps1 sandbox-down` / `.\hs.ps1 chaos [kill peer_a]` |
| — | `.\hs.ps1 status`, `sandbox-ps`, `sandbox-logs world`, `dashboard`, `docker-load`, `llm`, `energyplus`, `py <args>` |

### Rebuild image Docker tanpa internet

Kedua Dockerfile sekarang terdiri dari dua stage. Stage `deps` (apt + pip, butuh internet) disimpan di bundle sebagai `homeswarm-runtime-deps` dan `homeswarm-sim-deps`. Kalau image itu ada, `sandbox-up` mem-build dengan `--build-arg BASE=homeswarm-<n>-deps:latest`, sehingga yang dibangun ulang hanya layer kode dan perubahan kode di rumah tetap masuk ke container walau offline. Online/CI tetap bisa `docker build -f deploy/docker/runtime.Dockerfile .` seperti biasa. `-NoBuild` memakai image yang sudah ada.

Kalau `pyproject.toml` mendapat dependency baru, image `-deps` dan wheelhouse perlu dibuat ulang dengan `prepare-offline.ps1` di tempat yang ada internetnya.

## 5. Troubleshooting

| Gejala | Solusi |
|---|---|
| `.\hs.ps1` ditolak (execution policy) | Installer men-set `RemoteSigned` untuk CurrentUser. Kalau diblokir Group Policy: `powershell -ExecutionPolicy Bypass -File hs.ps1 …` |
| Installer keluar dengan kode 3010 | Restart Windows, jalankan `INSTALL.cmd` lagi |
| `Docker is not running` | Buka Docker Desktop, tunggu "Engine running". Login akun Docker tidak diperlukan (*skip*). Lalu `.\hs.ps1 docker-load` bila image belum dimuat |
| Virtualisasi mati (WSL 2 gagal start) | Aktifkan SVM Mode di BIOS (AMD) |
| Error path terlalu panjang saat install | Ekstrak ke `C:\` (bukan ke Documents\…\…) |
| Checksum gagal | File zip rusak saat disalin. Salin ulang, atau `INSTALL.cmd -SkipVerify` bila yakin |
| Port 8080/1883 bentrok | Hentikan aplikasi lain yang memakai port tersebut, atau ubah `ports` di `scripts/sandbox/gen_compose.py` |
