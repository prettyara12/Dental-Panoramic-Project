# 🦷 DentAI — Sistem Klasifikasi & Lokalisasi Penyakit Gigi

Sistem deteksi otomatis kondisi dan penyakit gigi dari citra radiograf panoramik (OPG) menggunakan **YOLOv8** dengan backbone **ResNet-50**, **Grad-CAM** explainability, dan asisten klinis **Google Gemini**. Ditujukan bagi dokter gigi terverifikasi sebagai *second opinion*.

📚 **Dokumentasi lengkap:** [`docs/`](docs/README.md) — PRD, arsitektur, diagram (use case, activity, sequence, class, ERD, DFD, deployment), API, database, model ML, design system, testing, panduan pengguna.

## ✨ Fitur Utama

- **Deteksi 31 kelas** patologi, restorasi, anomali, dan struktur anatomis gigi beserta bounding box dan confidence.
- **Grad-CAM per kelas** (heatmap & overlay) untuk menjelaskan area atensi model.
- **Validasi citra**: foto berwarna atau bukan radiograf gigi ditolak (heuristik OpenCV + Gemini Vision).
- **Interpretasi klinis otomatis** dan **chat konsultasi** berbahasa Indonesia medis, dengan sapaan sesuai waktu WITA.
- **Ground truth**: pencarian label otomatis dan unggah label YOLO `.txt` untuk komparasi.
- **Riwayat pemeriksaan** dan **riwayat sesi konsultasi** per dokter.
- **Verifikasi dokter**: registrasi wajib STR/SIP, disetujui Administrator; dashboard Admin untuk approve, tolak, reset sandi, dan hapus akun.

## 📋 Kelas Deteksi

Model mengklasifikasi dan melokalisasi **31 kondisi dan anomali gigi**:

| ID | Label Kelas | ID | Label Kelas |
|:--:|:------------|:--:|:------------|
| 0 | `Caries` | 16 | `Supra Eruption` |
| 1 | `Crown` | 17 | `TAD` |
| 2 | `Filling` | 18 | `abutment` |
| 3 | `Implant` | 19 | `attrition` |
| 4 | `Malaligned` | 20 | `bone defect` |
| 5 | `Mandibular Canal` | 21 | `gingival former` |
| 6 | `Missing teeth` | 22 | `metal band` |
| 7 | `Periapical lesion` | 23 | `orthodontic brackets` |
| 8 | `Retained root` | 24 | `permanent retainer` |
| 9 | `Root Canal Treatment` | 25 | `post - core` |
| 10 | `Root Piece` | 26 | `plating` |
| 11 | `impacted tooth` | 27 | `wire` |
| 12 | `maxillary sinus` | 28 | `Cyst` |
| 13 | `Bone Loss` | 29 | `Root resorption` |
| 14 | `Fracture teeth` | 30 | `Primary teeth` |
| 15 | `Permanent Teeth` | | |

*Daftar kelas diekstrak langsung dari metadata `model.names` checkpoint Ultralytics sebagai sumber kebenaran tunggal.*

## 🏗️ Arsitektur & Checkpoint Model

```
Input X-Ray → ResNet-50 (TorchVision) → SPPF → PAN-FPN Neck (C2f) → Detect Head (31 kelas) → NMS
                                                  ↓
                               Grad-CAM hook pada Neck P3 (fallback SPPF) → Heatmap Overlay
                                                  ↓
                                     Gemini → Interpretasi Klinis & Konsultasi
```

| Atribut | Nilai |
|---|---|
| Model | YOLOv8m + ResNet-50 (ImageNet pretrained), 42,3 juta parameter |
| Pelatihan | Ultralytics 8.4 di Kaggle, 50 epoch, imgsz 640, batch 16 |
| Validasi | Precision 0,539 · Recall 0,386 · mAP@0.5 0,329 · mAP@0.5:0.95 0,170 |
| Inferensi | conf 0,25 · IoU NMS 0,45 |

Checkpoint diletakkan di `model/checkpoints/` dengan nama `best_<backbone>.pt`. Aplikasi memakai **`best_resnet50.pt`** (diatur `AVAILABLE_BACKBONES` di `configs/config.py`); varian `resnet18/34/101/152` disimpan untuk eksperimen. Detail: [docs/model-ml.md](docs/model-ml.md).

## 🚀 Quick Start

### 1. Setup Environment

```bash
cd "Dental-Panoramic-Project"
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Konfigurasi

```bash
copy .env.example .env
```

Isi `.env`:
- `FLASK_SECRET_KEY` — string acak (wajib diganti di produksi)
- `SUPABASE_URL` + `SUPABASE_KEY` — database (wajib untuk login & riwayat)
- `GEMINI_API_KEY` — validasi citra & chatbot (dari [AI Studio](https://aistudio.google.com/apikey)); opsional `GEMINI_MODEL_NAME`

Siapkan tabel Supabase dan akun Admin pertama sesuai [docs/database.md](docs/database.md).

### 3. Jalankan

```bash
python run.py
```

Buka **http://127.0.0.1:5000**. Untuk publikasi lewat Cloudflare Tunnel jalankan `start_dentai.bat`; opsi Docker/Render/Vercel ada di [docs/deployment.md](docs/deployment.md).

> [!WARNING]
> **Training Skrip Manual (DEPRECATED):**
> `python model/scripts/train.py` adalah implementasi lama berbasis PyTorch kustom (3 kelas) dan **tidak digunakan** untuk versi sistem saat ini. Checkpoint saat ini dilatih dengan pipeline resmi Ultralytics di Kaggle.

## 📁 Struktur Proyek

```
├── run.py                     # Entry point lokal
├── start_dentai.bat           # Peluncur Flask + Cloudflare Tunnel (Windows)
├── configs/config.py          # Konfigurasi terpusat
├── app/                       # Flask web application
│   ├── routes/                # main, auth, detection, chatbot, admin
│   ├── services/              # detection, gemini, supabase, class_catalog
│   ├── templates/             # 10 halaman + base.html (termasuk admin/)
│   └── static/                # CSS, JavaScript, citra kelas, uploads
├── gradcam/                   # Explainability & inferensi
│   ├── inference.py           # DentalDetector pipeline
│   ├── gradcam.py             # GradCAM, GradCAM++, UltralyticsGradCAM
│   └── visualize.py           # Overlay, bbox, grid komparasi, ground truth
├── model/                     # Checkpoint + modul riset YOLOv8-ResNet kustom (legacy)
├── assets/                    # Citra referensi & label ground truth
├── database/schema.sql        # Skema tabel Supabase
├── tests/                     # Unit & integration tests
├── docs/                      # Dokumentasi lengkap
├── Dockerfile · Procfile · vercel.json
└── requirements.txt
```

## 🛠️ Teknologi

| Kategori | Teknologi |
|----------|-----------|
| Deep Learning | PyTorch, TorchVision, Ultralytics YOLOv8 |
| Explainability | Grad-CAM (HiResCAM-style pada Neck P3), Grad-CAM++ |
| Web Framework | Flask 3.1, Jinja2, Gunicorn |
| Database | Supabase (PostgreSQL) |
| AI Generatif | Google Gemini (teks & vision) |
| Computer Vision | OpenCV, Pillow, Albumentations |
| Deployment | Cloudflare Tunnel, Docker, Render/Railway, Vercel |
| Metodologi | TDSP (Team Data Science Process) |

## 🧪 Testing

```bash
pip install pytest
python -m pytest tests -v
```

Rincian suite dan skenario UAT: [docs/testing.md](docs/testing.md).

## ⚠️ Disclaimer

Sistem ini dikembangkan untuk keperluan penelitian akademis (Tugas Akhir/Skripsi).
Hasil deteksi **bukan diagnosis medis resmi**; keputusan diagnosis dan tindakan klinis tetap menjadi wewenang dokter gigi pemeriksa.

## 📄 Lisensi

© 2026 — Tugas Akhir / Skripsi
