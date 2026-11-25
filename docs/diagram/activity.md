# Activity & State Diagram

## 1. Registrasi dan Verifikasi Akun

```mermaid
flowchart TD
    A([Mulai]) --> B[Pengunjung membuka /auth/register]
    B --> C[Isi nama, email, sandi, instansi + unggah STR/SIP]
    C --> D{Semua kolom & berkas terisi?}
    D -- Tidak --> E[Flash: kolom wajib diisi] --> C
    D -- Ya --> F{Ekstensi pdf/png/jpg/jpeg dan ukuran ≤ 5 MB?}
    F -- Tidak --> G[Flash: format/ukuran tidak valid] --> C
    F -- Ya --> H[Simpan berkas ke uploads/str_documents]
    H --> I{Email sudah terdaftar?}
    I -- Ya --> J[Flash: email sudah terdaftar] --> C
    I -- Tidak --> K[Insert users: role=doctor, status=pending, sandi di-hash]
    K --> L[Redirect ke login + pesan menunggu approval]
    L --> M[Admin membuka dashboard, meninjau STR/SIP]
    M --> N{Keputusan Admin}
    N -- Setujui --> O[status = approved]
    N -- Tolak --> P[status = rejected]
    O --> Q([Dokter dapat login])
    P --> R([Login ditolak])
```

## 2. Deteksi Citra Panoramik

```mermaid
flowchart TD
    S([Mulai]) --> A[Dokter membuka /detect/]
    A --> B[Pilih / seret citra]
    B --> C[Pratinjau + badge Siap Dianalisis]
    C --> D[Klik Jalankan Deteksi]
    D --> E[Garis scan berjalan, tombol dinonaktifkan]
    E --> F[POST /detect/run]
    F --> G{Ekstensi jpg/jpeg/png?}
    G -- Tidak --> X1[Flash galat] --> A
    G -- Ya --> H[Simpan ke uploads/]
    H --> I{Saturasi warna tinggi?}
    I -- Ya --> X2[Tolak: bukan radiograf, hapus berkas] --> A
    I -- Tidak --> J{Gemini Vision: radiograf gigi?}
    J -- Tidak --> X2
    J -- Ya / API gagal: heuristik lolos --> K{Checkpoint tersedia?}
    K -- Tidak --> X3[Flash: checkpoint tidak ditemukan] --> A
    K -- Ya --> L[Inferensi YOLOv8-ResNet50 conf 0.25, NMS 0.45]
    L --> M{Grad-CAM dicentang?}
    M -- Ya --> N[Grad-CAM per kelas pada Neck P3 / SPPF]
    M -- Tidak --> O
    N --> O[Cari label ground truth]
    O --> P[Simpan visualisasi + info.json ke results/id]
    P --> Q[Insert rekam ke history]
    Q --> R[Thread latar: Gemini explain_detection → simpan analisis]
    Q --> T[Redirect /detect/result/id]
    T --> U[Halaman hasil memuat citra + skeleton interpretasi]
    U --> V[AJAX /detect/api/explain/id]
    V --> W([Interpretasi tampil])
```

## 3. Konsultasi Klinis

```mermaid
flowchart TD
    A([Mulai]) --> B[Dokter mengetik pesan]
    B --> C{Konteks?}
    C -- result_id --> D[Ambil rekam history + chat_history]
    C -- session_id --> E[Ambil chat_sessions]
    C -- tidak ada --> F[Konsultasi umum baru]
    D & E & F --> G[Susun prompt: konteks + waktu WITA + riwayat]
    G --> H[Kirim ke model Gemini utama]
    H --> I{Berhasil?}
    I -- Kuota habis --> J{Masih ada model cadangan?}
    J -- Ya --> H2[Coba model berikutnya] --> I
    J -- Tidak --> K[Pesan batas kuota]
    I -- Ya --> L{Jenis sesi}
    L -- Pemeriksaan --> M[Update history.chat_history]
    L -- Umum lama --> N[Update chat_sessions]
    L -- Baru --> O[Buat sess_xxxxxxxx, judul = 42 karakter pertama]
    M & N & O --> P([Tampilkan jawaban])
    K --> P
```

## 4. State Diagram Status Akun Dokter

```mermaid
stateDiagram-v2
    [*] --> pending : Registrasi
    pending --> approved : Admin menyetujui
    pending --> rejected : Admin menolak
    approved --> rejected : Admin menonaktifkan
    rejected --> approved : Admin menyetujui ulang
    approved --> [*] : Admin menghapus akun
    pending --> [*] : Admin menghapus akun
    rejected --> [*] : Admin menghapus akun

    note right of approved : Satu-satunya status yang boleh login
    note right of rejected : Juga mencakup nilai suspended
```

## 5. Unggah Ground Truth Manual

```mermaid
flowchart TD
    A([Tab Ground Truth kosong]) --> B[Dokter memilih berkas .txt YOLO]
    B --> C[POST /detect/upload-ground-truth/id]
    C --> D{Rekam ada & berkas .txt?}
    D -- Tidak --> X[JSON galat 400/404]
    D -- Ya --> E[Simpan label ke assets/labels/subfolder kelas]
    E --> F[Parse anotasi kotak / poligon]
    F --> G{Anotasi valid?}
    G -- Tidak --> X
    G -- Ya --> H[Render result_ground_truth + per kelas]
    H --> I[Bangun ulang grid komparasi 3 panel]
    I --> J[Update info.json has_ground_truth]
    J --> K([Tab Ground Truth menampilkan visualisasi])
```
