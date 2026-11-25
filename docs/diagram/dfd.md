# Data Flow Diagram

## Level 0: Diagram Konteks

```mermaid
flowchart LR
    D[/Dokter Gigi/]
    A[/Administrator/]
    P[/Pengunjung/]
    G[/Google Gemini API/]
    SB[/Supabase/]

    SYS(("Sistem DentAI"))

    P -- data registrasi + STR/SIP --> SYS
    SYS -- informasi & katalog kelas --> P
    D -- kredensial, citra OPG, label GT, pesan chat --> SYS
    SYS -- hasil deteksi, Grad-CAM, interpretasi, jawaban AI, riwayat --> D
    A -- kredensial, keputusan approval, sandi baru --> SYS
    SYS -- daftar dokter, statistik, dokumen STR/SIP --> A
    SYS -- citra / prompt + konteks --> G
    G -- validasi, interpretasi, jawaban --> SYS
    SYS -- query & rekam --> SB
    SB -- data pengguna, riwayat, sesi --> SYS
```

## Level 1

```mermaid
flowchart TB
    D[/Dokter/]
    A[/Admin/]
    G[/Gemini API/]

    P1((1.0 Autentikasi & Registrasi))
    P2((2.0 Validasi Citra))
    P3((3.0 Deteksi & Grad-CAM))
    P4((4.0 Interpretasi Klinis))
    P5((5.0 Konsultasi Chat))
    P6((6.0 Manajemen Riwayat))
    P7((7.0 Administrasi Akun))
    P8((8.0 Ground Truth))

    DS1[(D1 users)]
    DS2[(D2 history)]
    DS3[(D3 chat_sessions)]
    DS4[(D4 Berkas uploads/results)]
    DS5[(D5 Checkpoint model)]
    DS6[(D6 assets/labels)]

    D -- email, sandi, STR/SIP --> P1
    P1 <--> DS1
    P1 -- sesi login --> D

    D -- citra OPG --> P2
    P2 -- citra --> G
    G -- is_dental_xray --> P2
    P2 -- citra valid --> P3
    DS5 -- bobot ResNet50 --> P3
    DS6 -- label GT otomatis --> P3
    P3 -- visualisasi + info.json --> DS4
    P3 -- rekam deteksi --> DS2
    P3 -- konteks deteksi --> P4
    P4 -- prompt --> G
    G -- teks --> P4
    P4 -- gemini_analysis --> DS2
    P4 -- interpretasi --> D

    D -- pesan --> P5
    DS2 -- konteks + chat_history --> P5
    P5 <--> DS3
    P5 -- prompt + waktu WITA --> G
    G -- jawaban --> P5
    P5 -- jawaban --> D

    D -- lihat / hapus --> P6
    P6 <--> DS2
    P6 -- daftar riwayat --> D

    D -- label .txt --> P8
    P8 --> DS6
    P8 -- visualisasi GT --> DS4

    A -- approve / reject / reset / hapus --> P7
    P7 <--> DS1
    P7 -- hapus riwayat dokter --> DS2
    P7 -- daftar & statistik --> A
```
