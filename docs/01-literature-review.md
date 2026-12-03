# 01 — Tinjauan Literatur

> Catatan verifikasi: referensi bertanda **†** ditemukan dan dicek ringkasannya lewat pencarian web saat dokumen ini disusun (Nov 2026). Referensi tanpa tanda adalah karya klasik/terkenal yang dikutip dari pengetahuan umum. **Cek ulang detail angka sebelum dikutip di laporan akhir.** Sebagian sumber berupa preprint yang belum tentu peer-reviewed.

## 1. Peta bidang

```mermaid
mindmap
  root((HomeSwarm))
    MARL
      CTDE: MAPPO, QMIX
      Komunikasi: CommNet, TarMAC
      Hierarkis: Feudal / Options
      Energi: CityLearn, demand response
    Federated & Decentralized
      FedAvg / FedProx
      Gossip learning
      Swarm learning
      Federated distillation: FedMD, FedDF
      Split learning
      Federated RL HVAC
    TinyML
      On-device training 256KB
      TinyFedTL, TinyFed, TinyReptile
      Flash endurance
    Safe RL
      Shielding
      CMDP / Lagrangian
      Barrier certificates
    LLM Smart Home
      SAGE, Sasha
      Harmony (local LLM)
    Data
      CASAS, ARAS
      UK-DALE, REFIT
      ecobee DYD
```

## 2. Multi-Agent RL untuk bangunan dan rumah

- **CityLearn**† (Vázquez-Canteli et al., 2019/2020). Lingkungan Gym/Gymnasium untuk MARL demand response di distrik bangunan, dengan model heat pump, pemanas listrik, dan baterai. Mendukung mode terpusat dan *decentralized-independent*. Skor dinormalisasi terhadap rule-based controller (RBC); skor < 1 berarti lebih baik dari RBC. **Relevansi:** benchmark eksternal untuk agen energi kita, agar hasil bisa dibandingkan dengan literatur. https://pypi.org/project/CityLearn/
- **Demand-side scheduling dengan MARL CTDE**† (arXiv 2005.01979). Tiap rumah tangga diperlakukan sebagai agen terdesentralisasi dengan observabilitas parsial dan critic terpusat saat training. **Relevansi:** pola CTDE yang sama kita pakai di level ruangan. https://pdf.arxiv.org/pdf/2005.01979
- **MA-PPO terdesentralisasi untuk residential DR**† (AAMAS 2023 extended abstract). Agen hanya bertukar informasi dengan sejumlah tetangga terbatas demi skalabilitas. **Relevansi:** inspirasi graf komunikasi lokal antar-ruangan. https://www.southampton.ac.uk/~eg/AAMAS2023/pdfs/p2502.pdf
- **Independent Q-learning untuk fleksibilitas energi residensial**† (arXiv 2203.03417). Melaporkan bahwa koordinasi menurun saat sistem membesar di bawah observabilitas parsial. **Relevansi:** motivasi kenapa kita butuh CTDE dan komunikasi, bukan sekadar agen independen. https://arxiv.org/abs/2203.03417v2
- **Multi-agent untuk smart buildings**† (arXiv 1803.03491). Melaporkan MAS mengungguli single-agent yang sebanding. https://arxiv.org/abs/1803.03491v1
- **Collective deep RL untuk HEMS skala besar**† (IJCAI 2019). https://ijcai.org/proceedings/2019/89.md
- **MAPPO**: Yu et al., *The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games* (NeurIPS 2022). Baseline CTDE yang kuat dan sederhana.
- **QMIX**: Rashid et al. (ICML 2018). Value decomposition monotonic, cocok untuk aksi diskrit.
- **JaxMARL**† (arXiv 2311.10090). Implementasi IPPO, MAPPO, dan QMIX di JAX dengan interface mirip PettingZoo; vectorized training jauh lebih cepat. **Relevansi:** referensi implementasi dan opsi akselerasi simulasi. https://github.com/FLAIROx/JaxMARL
- **Komunikasi terpelajar**: CommNet (Sukhbaatar et al., 2016) dan TarMAC (Das et al., 2019, komunikasi bertarget dengan attention).
- **Hierarkis**: FeUdal Networks (Vezhnevets et al., 2017) dan Options framework (Sutton et al., 1999). Manajer menetapkan sub-goal, pekerja mengeksekusi.

## 3. Federated RL untuk HVAC dan bangunan

- **Hagström, Garg & Oliveira, *Employing Federated Learning for Training Autonomous HVAC Systems*** † (Energy & Buildings 2025; arXiv 2405.00389). Policy HVAC global diperoleh dengan mengagregasi policy lokal dari bangunan di zona iklim berbeda. FL meningkatkan kecepatan belajar dan generalisasi. Tesis terkait membandingkan federated SAC vs TD3; SAC memberi keseimbangan energi–komfort yang lebih baik. https://arxiv.org/pdf/2405.00389
- **Lee et al. (2021)**† (dikutip di Hagström). FedRL untuk penjadwalan energi HVAC di tiga bangunan dengan PV dan storage bersama.
- **Fujita et al. (2022)**† (dikutip di Hagström). SAC + FedAvg untuk HVAC; konvergensi lebih cepat, tetapi belum mencapai kontrol ideal pada operasi normal.
- **Review distributed RL building-to-district**† (EC3 2026). Menekankan kebutuhan pendekatan yang privacy-aware dan bisa di-deploy. https://ec-3.org/publication/ec32026_380/
- **Review FL untuk smart buildings**† (MDPI *Computers* 14(4):124). Mencakup efisiensi energi, thermal comfort, dan deteksi anomali, tetapi tidak fokus pada RL. https://mdpi.com/2073-431X/14/4/124

**Gap:** hampir semua kerja FedRL beroperasi di level **antar-bangunan**. Hampir tidak ada yang menggabungkan FedRL dengan MARL **di dalam satu rumah** yang perangkatnya heterogen (MCU + SBC), yang menjadi fokus HomeSwarm.

## 4. Federated / decentralized learning untuk IoT

- **FedAvg** (McMahan et al., AISTATS 2017) dan **FedProx** (Li et al., MLSys 2020, lebih stabil di data non-IID).
- **Gossip Learning as a Decentralized Alternative to FL**† (Hegedűs, Danner & Jelasity, DAIS 2019). Tanpa server agregasi. Kinerjanya sebanding dengan FL dan lebih baik ketika data tersebar merata. https://dl.ifip.org/hal-02319574v1
- **GLow**† (arXiv 2501.10463). Strategi gossip learning tersimulasi berbasis **Flower**. Makalah ini juga mencatat bahwa Flower bawaan hanya punya strategi FL vanilla. **Relevansi:** titik awal implementasi gossip di Flower. https://arxiv.org/html/2501.10463v1
- **AdaStair / AdaLoss**† (Fraunhofer, CoNEXT DistributedML 2023). Gossip FL untuk MCU dalam mesh WiFi ad-hoc parsial, dengan kuantisasi untuk mengurangi biaya komunikasi. https://publica.fraunhofer.de/handle/publica/457711
- **Asynchronous P2P gossip learning untuk IoT**† (Rizzo et al., WCNC). https://iris.unito.it/bitstream/2318/2077408/1/WCNC%20GL.pdf
- **Swarm Learning** (Warnat-Herresthal et al., *Nature* 2021). Pembelajaran terdesentralisasi dengan koordinasi berbasis blockchain. Kita mengambil idenya (tanpa server), tetapi tidak blockchain-nya.
- **D-PSGD** (Lian et al., NeurIPS 2017). Dasar teori decentralized SGD.
- **FedMD**† (Li & Wang 2019, arXiv 1910.03581) dan **FedDF**† (Lin et al., NeurIPS 2020, arXiv 2006.07242). Federated distillation untuk klien dengan **arsitektur berbeda**. Studi serverless 2024† (arXiv 2402.07295) menemukan FedDF rata-rata lebih akurat dan lebih tahan terhadap non-IID ekstrem dibanding FedMD. **Relevansi:** ESP32 dan Pi tidak bisa memakai arsitektur yang sama, sehingga distilasi menjadi kunci.
- **Split learning di edge heterogen**†: EdgeSplit (arXiv 2403.15815), P3SL (arXiv 2507.17228, diuji pada Jetson Nano dan Raspberry Pi), serta studi empiris FL vs SplitNN pada Raspberry Pi (arXiv 2003.13376) yang mencatat model berjuta parameter seperti MobileNet tidak layak untuk perangkat tersebut. **Relevansi:** opsi untuk ESP32 yang hanya menjalankan "kepala" model, sementara Pi menjalankan sisanya. Dijadikan eksperimen opsional.
- **Flower**† (Beutel et al., arXiv 2007.14390). Punya contoh resmi untuk Raspberry Pi dan Jetson sebagai klien. Disarankan Pi 4 ke atas dengan RAM ≥ 4GB; TensorFlow gagal terpasang di Pi Zero (512MB). https://flower.ai/docs/examples/embedded-devices.html

## 5. TinyML dan on-device training

- **On-Device Training Under 256KB Memory**† (Lin et al., NeurIPS 2022, MIT Han Lab). Memakai sparse update dan Tiny Training Engine; memori turun dari 303MB menjadi 149KB untuk transfer learning (MobileNetV2-w0.35) di STM32F746. https://arxiv.org/abs/2206.15472
- **MCUNet** (Lin et al., NeurIPS 2020). Co-design NAS dan inference engine untuk MCU.
- **TinyFedTL**† (arXiv 2110.01107). Federated transfer learning pertama di MCU (Arduino, 1MB flash, 256KB SRAM).
- **TinyFed**†. Siklus FL penuh di ESP32 untuk deteksi anomali suhu, kelembapan, luminositas, dan tegangan. **Relevansi langsung** untuk sensor node kita.
- **TinyReptile**† (arXiv 2304.05201). Federated meta-learning di MCU. Relevan untuk adaptasi cepat ke rumah baru.
- **TinySLFL / flash endurance di ESP32-S3**† (MDPI *Electronics* 15(10):2084). **Peringatan penting:** write amplification dan update per-step dapat menghabiskan siklus program/erase flash ESP32 dalam hitungan hari. **Implikasi desain:** bobot yang di-fine-tune harus disimpan di RAM/PSRAM dan di-checkpoint ke flash secara jarang (misalnya per jam atau per hari). https://www.mdpi.com/2079-9292/15/10/2084
- **Review ML untuk MCU**† (arXiv 2205.14550).

## 6. Safe RL untuk kontrol bangunan

- **Shielding** (Alshiekh et al., AAAI 2018). Shield memfilter aksi tidak aman sebelum dieksekusi.
- **CMDP / Lagrangian PPO** (Ray et al., *Safety Gym* 2019).
- **Neural barrier certificates (BOREALIS)**† (MDPI *Energies* 18(19):5313). Membatasi ruang aksi agar menghormati thermal comfort. https://www.mdpi.com/1996-1073/18/19/5313
- **PROF, differentiable projection layer**† (Chen et al.). https://par.nsf.gov/servlets/purl/10315532
- **Safe DRL untuk HVAC multi-zona residensial**† (arXiv 2608.17235). PPO mengurangi comfort violation 67% vs rule-based, disertai sertifikat keselamatan formal. https://arxiv.org/pdf/2608.17235
- **Constrained RL untuk heat pump (simulator I4B)**†.

**Keputusan desain:** gunakan dua lapis. Lapis pertama adalah **shield aturan keras** (deterministik, bisa diaudit). Lapis kedua adalah **Lagrangian/CMDP** untuk constraint lunak (comfort violation ≤ ε).

## 7. LLM dan agen bahasa untuk smart home

- **SAGE** (Rivkin et al., 2023, *Smart home Agent with Grounded Execution*) dan **Sasha** (King et al., 2024, penalaran goal-oriented untuk perintah ambigu). Keduanya agen LLM yang mengontrol perangkat rumah.
- **Harmony**† (arXiv 2410.14252). Agen rumah berbasis **Llama3-8B lokal** dengan kinerja mendekati sistem berbasis GPT-4, bersifat offline dan proaktif.
- **AdaHome**† (arXiv 2607.18034). Smart home assistant dengan small language model lokal.
- **home-llm**† (acon96). LLM lokal kecil yang di-fine-tune untuk function calling Home Assistant. Integrasi Ollama di HA juga ada.

**Posisi HomeSwarm:** LLM **tidak** dipakai sebagai kontroler langsung karena lambat, mahal di Pi, dan tidak bisa menjamin konsistensi. LLM dipakai sebagai **goal/constraint translator**: "aku mau tidur" diterjemahkan menjadi `{mode: sleep, lux_max: 5, temp: 26±0.5, quiet: true}`. Kontrol tetap dijalankan oleh agen RL dan dijaga oleh shield. Ini lapisan opsional (Fase 6).

## 8. Dataset publik relevan

| Dataset | Isi | Kegunaan di HomeSwarm |
|---|---|---|
| **CASAS**† (WSU) | Sensor ambient (PIR, pintu, suhu) dengan label aktivitas; free-living dan scripted, termasuk multi-penghuni | Pretrain model aktivitas; fitting model perilaku penghuni di simulator. https://zenodo.org/records/17180309 |
| **ARAS**† (Boğaziçi) | 2 rumah, multi-penghuni, 2 bulan, 27 aktivitas | Validasi lintas-dataset; model multi-occupant |
| **UK-DALE**† (Kelly & Knottenbelt 2015) | Daya per-appliance (6 detik) dan agregat rumah, 5 rumah | Profil daya appliance di simulator; NILM. https://arxiv.org/abs/1404.0284 |
| **REFIT**† (Murray et al. 2017) | 20 rumah, ~2 tahun, agregat + 9 appliance @ 8 detik | Profil beban yang beragam (non-IID antar rumah). https://www.nature.com/articles/sdata2016122 |
| **ecobee Donate Your Data**† | Thermostat 5 menit: setpoint, suhu dalam, RH, motion, runtime HVAC | Model preferensi setpoint dan okupansi; kalibrasi termal. Subset publik 1.000 rumah (2017) di OSTI/OpenEI. https://www.osti.gov/biblio/1854924 |
| **EPW weather** (climate.onebuilding.org) | Cuaca per jam, termasuk kota-kota Indonesia (Jakarta, Surabaya, Bandung) | Input termal dan matahari simulator. Konteks iklim tropis. |

## 9. Gap yang diisi HomeSwarm (kontribusi)

1. **MARL intra-rumah dengan perangkat heterogen nyata.** Kebanyakan MARL energi bekerja di level antar-rumah atau distrik. Kita bekerja di level ruangan dan perangkat dengan constraint MCU dan SBC.
2. **Stigmergi (Home Field Map berbasis CRDT) sebagai medium koordinasi.** Kita membandingkannya dengan komunikasi terpelajar (TarMAC) dan tanpa komunikasi. Konsep ini lazim di swarm robotics tetapi jarang di smart home.
3. **Gossip + federated distillation antar-tier (MCU ↔ SBC)** dalam satu rumah, dengan model persepsi yang hidup di dua kelas perangkat.
4. **Evaluasi ketahanan sistem terdistribusi** (node crash, partisi jaringan) sebagai metrik kelas satu, bukan hanya reward.
5. **Kontrol iklim tropis** (dominan pendinginan, kelembapan tinggi, gorden sebagai kontrol beban surya). Literatur HVAC RL banyak berfokus pada iklim dingin.
6. **Generalization ke layout baru** lewat policy GNN yang dilatih pada rumah prosedural.

## 10. Addendum: algoritma dan data terbaru (riset desain, Nov 2026)

**MARL SOTA**
- **Sable**† (Mahjoub et al., ICML 2025). Sequence model berbasis retention; skalabel >1000 agen; mengungguli baseline di 34/45 tugas. Implementasi dirawat di Mava. https://arxiv.org/abs/2410.01706
- **MAT**† (Wen et al., NeurIPS 2022). MARL sebagai sequence modeling. https://arxiv.org/abs/2205.14953
- **Extended benchmarking MARL**† (arXiv 2502.04773). HAPPO dan MAT-DEC tidak konsisten di berbagai benchmark. https://arxiv.org/html/2502.04773v2
- **MAGPO**† (ICLR 2026). Menyebut Sable dan MAT sebagai SOTA online; baseline di Mava. https://arxiv.org/pdf/2507.18059
- **HARL: HAPPO/HATRPO** (JMLR 2024) dan **HASAC**† (ICLR 2024 spotlight). Library PyTorch PKU-MARL. https://github.com/PKU-MARL/HARL
- **PQN**† (Gallici et al., ICLR 2025). TD tanpa replay buffer dan target network berkat LayerNorm; kompetitif dengan QMIX di SMAX. https://github.com/mttga/purejaxql
- **SimBa**† (ICLR 2025) / **SimbaV2**† (arXiv 2502.15280). Arsitektur jaringan RL yang skalabel.

**Model-based / offline**
- **TD-MPC2**† (ICLR 2024), **MARIE**† (arXiv 2406.15836, world model multi-agen hanya saat training), **MAZero**† (ICLR 2024), **Graph Dreamer**† (NeurIPS 2025, direncanakan untuk HVAC multi-zona).
- **Flow Q-Learning (FQL)**† (Park et al., ICML 2025). Offline dan offline-to-online RL. https://arxiv.org/abs/2502.02538

**Safe MARL**
- **MACPO & MAPPO-Lagrangian**† (Gu et al., arXiv 2110.02793). https://arxiv.org/abs/2110.02793
- Graph CBF untuk safe MARL (AAMAS 2026 extended abstract)†.

**Bangunan/energi**
- **CityLearn Challenge 2023**†: juara control track adalah **CHESCA** (hierarkis, ECAI 2024); peringkat 2 HKUST (forecast LightGBM/kNN + MPC). Juara 2021 memakai evolutionary search (AAAI 2023). **Pelajaran:** baseline MPC/hierarkis wajib ada.
- **Decentralized MARL thermal comfort multi-zona dengan transfer RL**† (Tariq et al., *Energy* 2025). https://ideas.repec.org/a/eee/energy/v332y2025ics0360544225027240.html
- **MADRL HVAC occupant-centric**† (Liu et al., *Energy & Buildings* 2024). Biaya −51% vs rule-based, −4.3% vs single-agent DRL.
- **Evaluasi RL kontrol bangunan (Smart Buildings Control Suite)**† (Goldfeder et al., ICCVW 2025).

**HAR, forecasting, FL**
- **AttCLHAR**† (Sensors 2024, SimCLR + self-attention, CASAS Aruba/Milan); **CARE**† (2025, robust terhadap sensor rusak dan layout); **TDOST**† (deskripsi teks sensor untuk transfer layout).
- **Time-series foundation models**†: Chronos-Bolt, **Chronos-2** (arXiv 2510.15821), TimesFM 2.5, Moirai 2, TinyTimeMixer (~1M param).
- **DFedSAM**† (arXiv 2302.04083) dan **DPFL**† (AISTATS 2025) untuk decentralized/personalized FL.
- **AIfES**† (Fraunhofer IMS): training FNN on-device di Arduino/ESP32.

**HPO untuk RL**
- **Eimer, Lindauer, Raileanu (ICML 2023)**†: pisahkan seed tuning dan test; DEHB unggul pada budget besar; PBT rentan overfit. https://github.com/facebookresearch/how-to-autorl
- **DEHB**† (arXiv 2105.09821); **joint reward-shape + HPO**† (Dierkes et al., RLC 2024).
- **Eureka**† (LLM reward design, arXiv 2310.12931); **LEARN-Opt**† (arXiv 2511.19355, variansi tinggi).

**Data tambahan**
- **SmartSense**† (SmartThings, riwayat kontrol perangkat): https://github.com/snudatalab/SmartSense
- **IFTTT recipes**† (arXiv 2110.00068), **EdgeWisePersona**† (arXiv 2505.11417), **Open-Meteo ERA5**†: https://open-meteo.com/en/docs/historical-weather-api
- **SNI 03-6572-2001**†: rentang suhu efektif "nyaman optimal" 22.8–25.8 °C (cek dokumen asli).

## 11. Bacaan prioritas (urut)

1. MAPPO paper, lalu kode JaxMARL atau CleanRL untuk PPO.
2. CityLearn paper dan dokumentasinya.
3. Hagström et al. 2025 (FedRL HVAC).
4. Hegedűs et al. 2019 (Gossip) dan GLow.
5. FedDF.
6. On-Device Training Under 256KB, lalu TinyFed.
7. Alshiekh et al. 2018 (Shielding).
8. Harmony / SAGE (opsional, untuk Fase 6).
9. Sable (ICML 2025) + dokumentasi Mava; HASAC/HARL; PQN.
10. Eimer et al. 2023 (HPO untuk RL) sebelum menjalankan HPO apa pun.
11. Paper CHESCA (juara CityLearn 2023), sebagai referensi baseline hierarkis/MPC.
12. FQL (ICML 2025), menjelang Fase 5 (offline fine-tune).
