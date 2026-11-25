# Use Case Diagram

```mermaid
flowchart LR
    P(["👤 Pengunjung Publik"])
    D(["👤 Dokter Gigi"])
    A(["👤 Administrator"])
    G[["Google Gemini API"]]
    S[["Supabase"]]

    subgraph SYS["Sistem DentAI"]
        UC1(["Melihat beranda & katalog 31 kelas"])
        UC2(["Melihat halaman Tentang Riset"])
        UC3(["Mendaftar akun + unggah STR/SIP"])
        UC4(["Login / Logout"])
        UC5(["Mengunggah citra panoramik"])
        UC6(["Validasi citra radiograf"])
        UC7(["Deteksi 31 kelas YOLOv8-ResNet50"])
        UC8(["Membuat Grad-CAM heatmap"])
        UC9(["Melihat hasil: Deteksi, Grad-CAM, Komparasi"])
        UC10(["Mengelola Ground Truth"])
        UC11(["Membaca interpretasi klinis AI"])
        UC12(["Konsultasi chat terkait pemeriksaan"])
        UC13(["Konsultasi klinis umum & riwayat sesi"])
        UC14(["Melihat & menghapus riwayat pemeriksaan"])
        UC15(["Mengelola profil & kata sandi"])
        UC16(["Melihat dashboard & dokumen STR/SIP"])
        UC17(["Menyetujui / menolak akun dokter"])
        UC18(["Reset kata sandi dokter"])
        UC19(["Menghapus akun dokter"])
    end

    P --- UC1 & UC2 & UC3
    D --- UC4 & UC5 & UC9 & UC10 & UC11 & UC12 & UC13 & UC14 & UC15
    A --- UC4 & UC15 & UC16 & UC17 & UC18 & UC19

    UC5 -. include .-> UC6
    UC5 -. include .-> UC7
    UC7 -. extend .-> UC8
    UC9 -. include .-> UC11

    UC6 --- G
    UC11 --- G
    UC12 --- G
    UC13 --- G
    UC3 --- S
    UC4 --- S
    UC14 --- S
    UC17 --- S
```

## Deskripsi Aktor

| Aktor | Deskripsi |
|---|---|
| Pengunjung Publik | Belum login; hanya halaman informasi dan registrasi. |
| Dokter Gigi | Peran `doctor` dengan status `approved`. |
| Administrator | Peran `admin`; tidak terkena pemeriksaan status verifikasi. |
| Google Gemini API | Validasi citra (vision), interpretasi klinis, dan chat. |
| Supabase | Penyimpanan pengguna, riwayat pemeriksaan, dan sesi chat. |

## Spesifikasi Use Case Utama

### UC5 s.d. UC9: Mendeteksi Kondisi Gigi

| Bagian | Isi |
|---|---|
| Aktor | Dokter Gigi |
| Prakondisi | Login dengan status `approved`; checkpoint `best_resnet50.pt` tersedia |
| Alur utama | 1. Dokter membuka `/detect/`. 2. Memilih atau menyeret citra JPG/PNG. 3. Sistem menampilkan pratinjau. 4. Dokter mencentang/menghapus centang Grad-CAM lalu menekan "Jalankan Deteksi". 5. Garis scan berjalan di atas citra. 6. Sistem memvalidasi citra, menjalankan deteksi dan Grad-CAM, menyimpan rekam. 7. Sistem menampilkan halaman hasil. |
| Alur alternatif | 2a. Format tidak didukung: pesan galat. 6a. Citra bukan radiograf gigi: ditolak, berkas dihapus. 6b. Checkpoint tidak ada: pesan galat. |
| Pascakondisi | Rekam tersimpan di `history`; artefak di `uploads/results/<id>/`; interpretasi AI disiapkan di latar belakang. |

### UC3 + UC17: Registrasi dan Verifikasi

| Bagian | Isi |
|---|---|
| Aktor | Pengunjung Publik, Administrator |
| Alur utama | 1. Pengunjung mengisi nama, email, sandi, instansi, dan mengunggah STR/SIP. 2. Sistem menyimpan akun berstatus `pending`. 3. Admin meninjau dokumen di dashboard. 4. Admin menyetujui. 5. Dokter dapat login. |
| Alur alternatif | 4a. Admin menolak: status `rejected`, login ditolak. 1a. Email sudah terdaftar / berkas > 5 MB / format salah: pesan galat. |

### UC12: Konsultasi Terkait Pemeriksaan

| Bagian | Isi |
|---|---|
| Aktor | Dokter Gigi |
| Prakondisi | Rekam pemeriksaan milik dokter ada |
| Alur utama | 1. Dokter mengetik pertanyaan di halaman hasil atau `/chat/?result_id=<id>`. 2. Sistem menyusun konteks (kelas terdeteksi, confidence, ringkasan analisis, waktu WITA). 3. Gemini menjawab. 4. Riwayat tersimpan pada rekam pemeriksaan. |
| Alur alternatif | 3a. Kuota habis: mencoba model cadangan; bila semua gagal, pesan batas kuota. 3b. Topik di luar kedokteran gigi: AI menolak dengan santun. |
