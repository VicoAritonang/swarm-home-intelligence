# 00 — Visi & Tujuan

## 1. Problem statement

Smart home saat ini umumnya **tersentralisasi dan reaktif**:

- **Cloud-centric.** Kontrol Tuya, Google, atau Alexa lewat cloud. Akibatnya ada latensi, rumah bergantung pada internet, dan data perilaku penghuni keluar rumah.
- **Rule-based.** Otomasi berbentuk "IF motion THEN lampu ON". Aturan seperti ini rapuh, tidak bisa beradaptasi, dan tidak bisa menyeimbangkan tujuan yang saling bertentangan (nyaman vs hemat).
- **Perangkat terisolasi.** Lampu tidak "tahu" bahwa gorden baru dibuka dan cahaya matahari sudah cukup. AC tidak tahu bahwa penghuni sedang menuju ruangan.
- **Embedded AI terbatas.** Kebanyakan smart device punya RAM puluhan hingga ratusan KB dan CPU lemah, sehingga hanya sebagian kecil yang mampu menjalankan model sendiri.

**Hipotesis besar:** jika perangkat-perangkat kecil (sensor, aktuator) dan beberapa node komputasi murah di rumah diperlakukan sebagai **swarm agen yang berkolaborasi**, yaitu berbagi persepsi, belajar bersama tanpa memusatkan data, dan bertindak terkoordinasi, maka rumah dapat mencapai tujuan multi-objektif **lebih baik daripada rule-based** dan **lebih tangguh daripada kontroler terpusat**. Semua komputasi tetap berjalan lokal.

## 2. Analogi swarm drone

| Swarm drone (mapping) | HomeSwarm |
|---|---|
| Tiap drone punya sensor parsial (kamera/LiDAR dengan FOV terbatas) | Tiap sensor node hanya melihat satu ruangan atau satu modalitas (PIR, mmWave, lux, suhu, suara) |
| Peta global dibangun dari fusi observasi parsial | **Home Field Map**: peta okupansi, termal, cahaya, dan aktivitas yang dibangun bersama (CRDT) |
| Task allocation (siapa memetakan area mana) | Alokasi tugas komputasi (node mana yang melatih model apa) dan alokasi anggaran energi (agen mana yang boleh menyalakan beban) |
| Tidak ada single point of failure | Jika satu node mati, agen ruangan lain tetap berjalan dengan policy lokal |
| Komunikasi terbatas bandwidth | Pesan antar-agen dibatasi byte; diukur dan dioptimasi |
| Formasi dan tujuan bersama | Tujuan rumah: komfort, energi, keamanan, antisipasi |

## 3. Tujuan (goals)

### G1 — Tujuan rumah (apa yang dioptimasi agen)
1. **Thermal comfort:** suhu dan kelembapan ruangan yang terisi berada dalam rentang preferensi penghuni.
2. **Visual comfort:** level lux dan color temperature sesuai aktivitas (membaca, nonton, tidur) dan ritme sirkadian.
3. **Energi & biaya:** minimalkan kWh dan biaya (termasuk skenario tarif TOU atau PV), serta minimalkan beban puncak.
4. **Antisipasi:** perangkat bertindak *sebelum* dibutuhkan (pre-cooling ruangan tujuan, lampu lorong sebelum orang lewat).
5. **Keamanan & anomali:** deteksi pola tak wajar (pintu terbuka saat rumah kosong, konsumsi listrik abnormal).
6. **Gangguan minimal:** minimalkan *override* manual oleh penghuni. Override adalah proxy utama untuk "AI-nya menyebalkan".

### G2 — Tujuan teknis (apa yang ingin dibuktikan)
1. MARL terdesentralisasi (CTDE) mengungguli rule-based dan menyamai/mendekati kontroler terpusat, sambil **lebih tangguh terhadap kegagalan node**.
2. Federated/gossip learning lintas ruangan menghasilkan model persepsi yang lebih baik daripada training lokal saja, **tanpa data mentah keluar dari node**.
3. Model yang layak dijalankan di MCU (ESP32-S3) dapat dihasilkan lewat distilasi dari model besar di Pi, dengan degradasi akurasi yang terukur.
4. Shared map (stigmergi) dan komunikasi terpelajar meningkatkan koordinasi dengan overhead komunikasi yang kecil.
5. Policy yang dilatih di simulasi dengan rumah prosedural dapat ditransfer ke rumah nyata (sim-to-real), dibuktikan lewat shadow mode.

### G3 — Tujuan portofolio
- Repo yang rapi, dapat direproduksi (config, seed, Docker), dan berisi dokumentasi arsitektur.
- Laporan teknis bergaya paper (≈8–12 halaman) dengan hasil eksperimen dan statistik yang benar.
- Video demo: rumah nyata dan dashboard Home Field Map secara live, termasuk demo "cabut satu Pi, rumah tetap jalan".
- Seri blog post (opsional).

## 4. Non-goals (agar scope terkendali)

- **Bukan** produk komersial dan **bukan** pengganti Home Assistant. HA boleh dipakai sebagai integrasi/UI.
- **Tidak** melatih model kamera/visi berat. Fokus pada sensor ambient yang ramah privasi. Kamera opsional dan di luar scope inti.
- **Tidak** membuat firmware Tuya custom. Perangkat Tuya diperlakukan sebagai aktuator/sensor "bodoh" via LAN (tinytuya/local-tuya) atau Zigbee.
- **Tidak** wajib blockchain. Desentralisasi dicapai lewat P2P messaging, CRDT, dan gossip learning.
- **Tidak** menjamin keamanan sistem kelistrikan. Perangkat bertegangan tinggi hanya memakai produk bersertifikat, bukan rakitan sendiri.

## 5. Research questions

| ID | Pertanyaan |
|----|-----------|
| RQ1 | Seberapa besar keuntungan MARL terdesentralisasi (MAPPO/QMIX) dibanding rule-based dan single-agent terpusat dalam trade-off komfort–energi rumah? |
| RQ2 | Bagaimana kinerja sistem terdegradasi saat terjadi kegagalan node, packet loss, dan sensor dropout, pada arsitektur terpusat vs terdesentralisasi? |
| RQ3 | Apakah shared Home Field Map (stigmergi) dan/atau komunikasi terpelajar meningkatkan koordinasi, dan berapa biaya byte-nya? |
| RQ4 | Apakah gossip learning dapat menyamai FedAvg berbasis server untuk model persepsi pada data ruangan yang non-IID? |
| RQ5 | Seberapa jauh model persepsi bisa dikompresi (distilasi + int8) agar berjalan dan di-fine-tune di ESP32-S3? |
| RQ6 | Seberapa cepat sistem beradaptasi terhadap preferensi individu dari sinyal override (bandit/preference learning)? |
| RQ7 | Apakah policy berbasis GNN yang dilatih pada rumah prosedural tergeneralisasi ke layout rumah yang belum pernah dilihat (termasuk rumah nyata)? |

## 6. Kriteria sukses (terukur)

| Kriteria | Target |
|---|---|
| Penghematan energi vs rule-based (sim, komfort setara) | ≥ 15% |
| Penurunan comfort violation (degree-hours) vs rule-based | ≥ 30% |
| Degradasi kinerja saat 1 dari 3 compute node mati | ≤ 10% (desentral) vs > 50% (terpusat) |
| Akurasi presence/activity federated vs lokal-saja | +5 poin F1 |
| Model persepsi di ESP32-S3 | ≤ 200 KB RAM, latensi inferensi ≤ 50 ms |
| Override rate setelah 2 minggu adaptasi (sim user model) | turun ≥ 40% dari minggu pertama |
| Shadow mode di rumah nyata | ≥ 80% kesesuaian aksi dengan pilihan penghuni/aturan aman, 0 pelanggaran shield |

Target ini adalah titik awal. Revisi setelah baseline pertama keluar (lihat [05](05-experiment-plan.md)).
