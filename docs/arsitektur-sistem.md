# Arsitektur Sistem DentAI

Dokumen ini menjelaskan struktur teknis DentAI sebagaimana terimplementasi. Diagram lengkap (use case, activity, sequence, class, ERD, DFD, deployment) ada di folder [`diagram/`](diagram/README.md).

---

## 1. Gaya Arsitektur

DentAI adalah **monolit berlapis** (*layered monolith*) berbasis Flask dengan pola *application factory* dan *blueprint*:

| Lapisan | Lokasi | Tanggung jawab |
|---|---|---|
| Presentasi | `app/templates/`, `app/static/` | Jinja2 + CSS token + JavaScript vanilla (tanpa framework frontend) |
| Routing / Controller | `app/routes/` | Validasi request, otorisasi sesi, orkestrasi service, respons HTML/JSON |
| Service | `app/services/` | Logika domain: deteksi, AI generatif, persistensi, katalog kelas |
| ML / Explainability | `gradcam/`, `model/` | Inferensi Ultralytics YOLO, Grad-CAM, visualisasi; modul riset legacy |
| Konfigurasi | `configs/config.py`, `.env` | Satu sumber konfigurasi path, ambang, dan kredensial |
| Eksternal | Supabase, Google Gemini | Basis data PostgreSQL dan LLM multimodal |

```mermaid
flowchart TB
    subgraph Client["Browser (Dokter / Admin)"]
        UI["Jinja2 HTML + style.css + main.js / chatbot.js"]
    end

    subgraph Flask["Flask App (app:create_app)"]
        direction TB
        subgraph BP["Blueprints"]
            MAIN["main  /"]
            AUTH["auth  /auth"]
            DET["detection  /detect"]
            CHAT["chatbot  /chat"]
            ADM["admin  /admin"]
        end
        subgraph SVC["Services"]
            DS["DetectionService (singleton)"]
            GS["GeminiService"]
            SS["SupabaseService"]
            CC["class_catalog"]
        end
        subgraph ML["ML Layer"]
            DD["DentalDetector"]
            UGC["UltralyticsGradCAM"]
            VIS["visualize.py"]
            YOLO["Ultralytics YOLO<br/>best_resnet50.pt"]
        end
    end

    FS[("Filesystem<br/>app/static/uploads<br/>assets/labels")]
    SB[("Supabase PostgreSQL<br/>users · history · chat_sessions")]
    GM["Google Gemini API<br/>(teks + vision)"]

    UI -- HTTP/HTTPS --> BP
    MAIN --> CC
    AUTH --> SS
    ADM --> SS
    DET --> DS & GS & SS
    CHAT --> GS & SS
    DS --> DD --> YOLO
    DD --> UGC
    DD --> VIS
    DS --> FS
    AUTH --> FS
    SS --> SB
    GS --> GM
```

---

## 2. Struktur Direktori

```
Dental-Panoramic-Project/
├── run.py                      # Entry point lokal (python run.py)
├── api/index.py                # Entry point Vercel (serverless)
├── Dockerfile · Procfile       # Kontainer & Gunicorn (Render/Railway/HF Spaces)
├── vercel.json
├── start_dentai.bat            # Peluncur Windows: Flask + Cloudflare Tunnel
├── cloudflared_config.yml      # Ingress tunnel dentai.tiarapretty.my.id → localhost:5000
├── requirements.txt · .env.example
├── configs/
│   ├── config.py               # Konfigurasi terpusat
│   └── dataset.yaml            # (legacy, 3 kelas)
├── app/
│   ├── __init__.py             # create_app(), registrasi blueprint, filter markdown
│   ├── routes/                 # main, auth, detection, chatbot, admin
│   ├── services/               # detection_service, gemini_service, supabase_service, class_catalog
│   ├── templates/              # 10 halaman + base.html (termasuk admin/dashboard.html)
│   └── static/                 # css/style.css, js/main.js, js/chatbot.js, images/classes, uploads/
├── gradcam/
│   ├── inference.py            # DentalDetector, parse_yolo_labels
│   ├── gradcam.py              # GradCAM, GradCAM++, UltralyticsGradCAM
│   └── visualize.py            # Overlay, bbox, grid komparasi, ground truth
├── model/
│   ├── checkpoints/            # best_resnet{18,34,50,101,152}.pt (aktif: resnet50)
│   ├── backbone/ neck/ head/   # Arsitektur YOLOv8-ResNet kustom (legacy/riset)
│   ├── yolov8_resnet.py · loss.py · blocks.py
│   ├── preprocessing.py · augmentation.py · dataset.py · dataloader.py
│   └── scripts/                # train.py (deprecated), evaluate.py, setup/split dataset
├── assets/                     # images/ & labels/ referensi dan ground truth
├── database/schema.sql         # DDL Supabase
├── tests/                      # Unit & integration tests (pytest)
└── docs/                       # Dokumentasi (folder ini)
```

---

## 3. Komponen Utama

### 3.1 Application Factory (`app/__init__.py`)

- Membatasi `torch.set_num_threads(2)` agar hemat memori di kontainer kecil.
- Mengatur `SECRET_KEY`, `MAX_CONTENT_LENGTH` (16 MB), dan `UPLOAD_FOLDER`.
- Mendaftarkan blueprint: `main` (`/`), `auth` (`/auth`), `detection` (`/detect`), `chatbot` (`/chat`), `admin` (`/admin`).
- Menyediakan filter Jinja `markdown` (ekstensi `extra`, `nl2br`) untuk merender respons AI.

### 3.2 DetectionService (`app/services/detection_service.py`)

- **Singleton** per proses (`get_instance()`), menyimpan cache `models` dan `detectors` per nama backbone.
- `get_detector(backbone)` memuat `model/checkpoints/best_<backbone>.pt` (fallback `best.pt` untuk default). Tidak pernah memakai bobot acak; bila tidak ada, melempar `FileNotFoundError`.
- `run_detection()` menjalankan `detect_with_gradcam()` atau `detect()`, mencari label ground truth, membuat `result_id` (8 karakter UUID), dan menyimpan artefak ke `uploads/results/<result_id>/`.
- `get_available_classes()` membaca daftar kelas dari `class_catalog` tanpa memuat model (startup cepat).

### 3.3 DentalDetector & Grad-CAM (`gradcam/`)

- `DentalDetector` membungkus objek Ultralytics `YOLO` (ambang confidence 0,25, IoU NMS 0,45).
- `UltralyticsGradCAM` memasang *forward/backward hook* secara dinamis: prioritas layer **Neck P3** (stride 8, resolusi tinggi), *fallback* ke layer **SPPF**. Tidak ada indeks layer yang di-*hardcode*.
- `save_results()` menghasilkan berkas: `result_detections.jpg`, `result_detections_class_<id>.jpg`, `result_gradcam_overlay[_class_<id>].jpg`, `result_gradcam_heatmap[_class_<id>].jpg`, `result_comparison[_<n>].jpg`, `result_ground_truth[_class_<id>].jpg`, serta `info.json` (metadata kelas terdeteksi & ground truth).

### 3.4 GeminiService (`app/services/gemini_service.py`)

- System prompt klinis dibangun dari daftar kelas model (persona *Clinical Radiologist Copilot*, sasaran dokter gigi, *guardrail* topik).
- Konteks waktu nyata WITA (`Asia/Makassar`) disuntikkan setiap permintaan agar sapaan sesuai jam.
- Rantai model cadangan saat kuota habis (HTTP 429): `GEMINI_MODEL_NAME` lalu model flash-lite/flash lain. Respons dibatasi 750 token, `temperature=0.3`.
- `validate_dental_xray()`: (1) pre-filter saturasi HSV OpenCV, (2) Gemini Vision mengembalikan JSON `{is_dental_xray, confidence, reason}`, (3) heuristik *offline* bila API gagal.
- `_fallback_response()` ketika API key kosong.

### 3.5 SupabaseService (`app/services/supabase_service.py`)

- Klien `supabase-py`; semua query riwayat difilter `user_id` pemilik.
- Autentikasi mandiri pada tabel `users` (bukan Supabase Auth): hash `werkzeug.security`, kolom `role` (`doctor`/`admin`) dan `status` (`pending`/`approved`/`rejected`/`suspended`).
- Kolom `chat_history`, `disease_class`, `bounding_box` disimpan sebagai teks JSON dan di-*parse* saat dibaca.

### 3.6 Katalog Kelas (`app/services/class_catalog.py`)

- `CLASS_CATALOG_DATA`: 31 entri berisi nama tampilan, kategori klinis, deskripsi radiografis, citra referensi dan thumbnail.
- `sync_class_catalog_images()` menyinkronkan citra dari `assets/images` ke `static/images/classes` (PNG + thumbnail WebP lebar 540 px) satu kali per proses.

---

## 4. Alur Data Utama

### 4.1 Deteksi

1. `POST /detect/run` (multipart: `image`, `gradcam`, `backbone`, opsional `ground_truth_label`).
2. Validasi ekstensi, simpan ke `uploads/`, validasi radiograf (`GeminiService.validate_dental_xray`).
3. `DetectionService.run_detection()` → YOLO → Grad-CAM per kelas → visualisasi → `info.json`.
4. `SupabaseService.save_detection()` menyimpan rekam ke tabel `history` (`gemini_analysis` masih kosong).
5. Thread *daemon* memanggil `explain_detection()` dan menyimpan hasilnya (`update_gemini_analysis`).
6. Redirect ke `/detect/result/<id>`; halaman memanggil `GET /detect/api/explain/<id>` (ambil cache atau sintesis baru).

### 4.2 Konsultasi

1. `POST /chat/send` dengan `message` dan salah satu `result_id` (pemeriksaan) atau `session_id` (umum).
2. Riwayat diambil dari DB, prompt disusun dengan konteks pemeriksaan, dikirim ke Gemini.
3. Riwayat baru disimpan ke `history.chat_history` atau `chat_sessions.chat_history`; bila belum ada sesi, dibuat `sess_<8hex>` dengan judul 42 karakter pertama pesan.

### 4.3 Verifikasi Dokter

`pending` (registrasi) → Admin `approve` → `approved` (bisa login) atau `reject` → `rejected` (ditolak login). Lihat [state diagram](diagram/activity.md#4-state-diagram-status-akun-dokter).

---

## 5. Keamanan

| Aspek | Implementasi |
|---|---|
| Autentikasi | Sesi Flask bertanda tangan (`SECRET_KEY`); kunci sesi: `user_id`, `user_name`, `user_email`, `role`, `avatar_url` |
| Otorisasi | Decorator `login_required` dan `admin_required` (`app/routes/auth.py`) |
| Kata sandi | `generate_password_hash` / `check_password_hash` (Werkzeug), minimal 6 karakter saat diubah |
| Unggahan | `secure_filename`, whitelist ekstensi, batas 16 MB (citra) dan 5 MB (STR/SIP) |
| Isolasi data | Query `history` dan `chat_sessions` selalu memakai filter `user_id` |
| Validasi konten | Penolakan citra non-radiograf sebelum inferensi |
| Catatan | RLS Supabase masih `allow all`; rute `/detect/results/<file>` publik; lihat [PRD §9](PRD.md#9-batasan--risiko-yang-diketahui) |

## 6. Kinerja & Sumber Daya

- Model dimuat sekali saat `DetectionService` pertama kali dibuat (*lazy singleton*) dan dipakai ulang.
- Daftar kelas untuk halaman publik tidak memicu pemuatan model.
- Interpretasi AI dijalankan di thread latar agar redirect ke halaman hasil tidak menunggu Gemini.
- Gunicorn: 1 worker dengan 2 sampai 4 thread untuk menjaga RAM PyTorch CPU.

## 7. Keputusan Arsitektur (ADR ringkas)

| No | Keputusan | Alasan |
|---|---|---|
| ADR-1 | Memakai checkpoint resmi Ultralytics alih-alih model PyTorch kustom | Pipeline pelatihan, augmentasi, dan NMS teruji; mendukung 31 kelas. |
| ADR-2 | Backbone ResNet-50 sebagai default tunggal (`AVAILABLE_BACKBONES = ["resnet50"]`) | Keseimbangan akurasi dan memori; varian lain tetap tersimpan untuk eksperimen. |
| ADR-3 | Grad-CAM pada Neck P3 dengan fallback SPPF | Resolusi spasial lebih tinggi untuk objek gigi kecil. |
| ADR-4 | Autentikasi kustom di tabel `users` | Memerlukan atribut domain (peran, status verifikasi, STR/SIP, instansi). |
| ADR-5 | Artefak gambar di filesystem, metadata di Supabase | Berkas besar tidak membebani DB; `info.json` menjadi cadangan bila DB belum tersinkron. |
| ADR-6 | Loader scan di atas citra, bukan overlay layar penuh | Konteks visual tetap terlihat dan sesuai dial MOTION 2. |
