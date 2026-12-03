# 10 — Glosarium

| Istilah | Arti |
|---|---|
| **Agen (agent)** | Entitas yang mengamati dan bertindak untuk memaksimalkan reward. Di sini: Room Agent, Energy Agent, Perception Agent. |
| **CTDE** | *Centralized Training, Decentralized Execution*. Saat training critic boleh melihat state global; saat eksekusi tiap agen hanya memakai observasi lokal. |
| **Dec-POMDP** | *Decentralized Partially Observable MDP*. Formalisme MARL kooperatif dengan observasi parsial. |
| **MAPPO / IPPO** | PPO multi-agen dengan critic terpusat / PPO independen per agen. |
| **QMIX** | Algoritma value-decomposition: Q tim = fungsi monoton dari Q tiap agen. |
| **TarMAC** | Komunikasi multi-agen terpelajar dengan attention (pesan bertarget). |
| **GNN / GATv2** | Graph Neural Network / Graph Attention Network v2. Policy yang bekerja di atas graf rumah. |
| **CMDP / Lagrangian** | MDP dengan constraint. Constraint ditangani lewat pengali Lagrange yang ikut dipelajari. |
| **Shield** | Filter deterministik yang mengganti aksi tidak aman sebelum dieksekusi. |
| **Stigmergi** | Koordinasi tidak langsung lewat modifikasi lingkungan bersama (seperti feromon semut). Di sini: Home Field Map. |
| **Home Field Map** | Peta keadaan rumah yang direplikasi dan dibangun bersama oleh semua node (okupansi, termal, cahaya, aktivitas, anomali). |
| **CRDT** | *Conflict-free Replicated Data Type*. Struktur data yang bisa di-merge tanpa koordinator dan selalu konvergen. |
| **LWW-register** | *Last-Writer-Wins register*. CRDT sederhana: nilai dengan timestamp terbaru menang. |
| **HLC** | *Hybrid Logical Clock*. Gabungan jam fisik dan logis untuk ordering event terdistribusi. |
| **HRW / rendezvous hashing** | Cara memilih pemilik suatu kunci secara deterministik tanpa koordinator; dipakai untuk placement agen. |
| **Federated Learning (FL)** | Training kolaboratif tanpa memindahkan data mentah; yang dipertukarkan hanya update model. |
| **FedAvg / FedProx** | Agregasi rata-rata berbobot / FedAvg dengan term proksimal untuk data non-IID. |
| **Gossip learning** | FL tanpa server: node bertukar dan me-merge model dengan tetangga acak. |
| **Federated distillation (FedMD / FedDF)** | Transfer pengetahuan antar model berbeda arsitektur lewat logit/prediksi pada data proxy. |
| **Split learning** | Model dipotong: bagian awal di perangkat, sisanya di server/peer; yang dikirim adalah aktivasi. |
| **Non-IID** | Data antar klien tidak berdistribusi sama (dapur ≠ kamar). |
| **TinyML** | ML di mikrokontroler (KB RAM, mW daya). |
| **TFLM** | TensorFlow Lite for Microcontrollers. |
| **Int8 quantization** | Representasi bobot/aktivasi 8-bit untuk menghemat memori dan mempercepat inferensi. |
| **Digital twin** | Model simulasi yang dikalibrasi agar meniru rumah nyata. |
| **System identification** | Mengestimasi parameter model fisik (R, C) dari data. |
| **Domain randomization** | Mengacak parameter simulasi saat training agar policy tahan terhadap perbedaan dunia nyata. |
| **Shadow mode** | Agen berjalan dan mengusulkan aksi di dunia nyata tetapi tidak mengeksekusinya; dipakai untuk evaluasi aman. |
| **HIL** | *Hardware-in-the-loop*. Fisika disimulasikan, tetapi software berjalan di hardware asli. |
| **Offline RL (IQL / CQL)** | RL dari dataset log tanpa interaksi baru; IQL/CQL mencegah overestimasi aksi di luar data. |
| **Contextual bandit / Thompson sampling** | Pemilihan aksi satu langkah berdasarkan konteks; Thompson menyampel dari posterior untuk eksplorasi. |
| **Shadow price** | Sinyal harga internal dari Energy Agent untuk mengoordinasikan konsumsi energi antar ruangan. |
| **RBC** | *Rule-Based Controller*. Baseline aturan tetap. |
| **TDH / VDH** | Thermal / Visual Discomfort (degree-)Hours. |
| **IQM** | *Interquartile Mean*. Agregat yang robust untuk hasil RL (dari `rliable`). |
| **EPW** | *EnergyPlus Weather file*. Data cuaca tahunan per jam. |
| **TOU** | *Time-of-Use tariff*. Tarif listrik yang berbeda menurut jam. |
| **mmWave (LD2410)** | Radar 24 GHz yang bisa mendeteksi orang diam (napas/mikro-gerak). |
