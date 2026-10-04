# 🦷 DentAI — Sistem Klasifikasi & Lokalisasi Penyakit Gigi

Sistem deteksi otomatis penyakit gigi dari citra panoramik X-ray menggunakan **YOLOv8** dengan backbone **ResNet**, **Grad-CAM** explainability, dan **Gemini AI** chatbot.

## 📋 Deskripsi

Proyek ini mengembangkan sistem berbasis deep learning untuk mengklasifikasi dan melokalisasi **31 kondisi dan anomali gigi** pada citra radiograf panoramik (OPG) menggunakan pipeline **Ultralytics YOLOv8** dengan varian backbone **ResNet**:

| ID | Label Kelas Patologi / Anomali Gigi | ID | Label Kelas Patologi / Anomali Gigi |
|:--:|:------------------------------------|:--:|:------------------------------------|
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

*Catatan: Daftar kelas di atas diekstrak langsung dari metadata `model.names` checkpoint Ultralytics sebagai sumber kebenaran tunggal.*

## 🏗️ Arsitektur & Checkpoint Model

Sistem inferensi menggunakan framework resmi **Ultralytics YOLOv8** dengan arsitektur backbone **ResNet** yang telah ditraining di Kaggle. File checkpoint bobot harus diletakkan pada folder `model/checkpoints/` dengan format penamaan:
- `best_resnet18.pt` (ResNet-18)
- `best_resnet34.pt` (ResNet-34)
- `best_resnet50.pt` (ResNet-50 — Default)
- `best_resnet101.pt` (ResNet-101)
- `best_resnet152.pt` (ResNet-152)

```
Input X-Ray → ResNet Backbone (TorchVision) → SPPF → PAN-FPN Neck → Detection Head (31 Kelas)
                                                 ↓
                                      Grad-CAM Hooks pada SPPF → Heatmap Overlay
                                                 ↓
                                         Gemini AI → Interpretasi Klinis
```

- **Framework**: Ultralytics YOLO (`from ultralytics import YOLO`)
- **Backbone Varian**: ResNet-18/34/50/101/152 (ImageNet Pretrained)
- **Explainability**: `UltralyticsGradCAM` dengan hook otomatis pada layer `SPPF`
- **Chatbot**: Google Gemini 2.5 Flash

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone / masuk ke direktori proyek
cd "Dental-Panoramic-Project"

# Buat virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### 2. Konfigurasi

```bash
copy .env.example .env
```

Edit `.env` dan isi:
- `GEMINI_API_KEY` — untuk AI chatbot (dari [AI Studio](https://aistudio.google.com/apikey))
- `SUPABASE_URL` + `SUPABASE_KEY` — untuk database cloud (opsional)

### 3. Checkpoint Model

Pastikan file checkpoint hasil training diletakkan di `model/checkpoints/`:
```bash
model/checkpoints/
├── best_resnet18.pt
├── best_resnet34.pt
├── best_resnet50.pt
├── best_resnet101.pt
└── best_resnet152.pt
```

### 4. Jalankan Web App

```bash
python run.py
```

Buka browser: **http://127.0.0.1:5000**

> [!WARNING]
> **Training Skrip Manual (DEPRECATED):**  
> Skrip `python model/scripts/train.py` merupakan implementasi lama berbasis PyTorch custom (3 kelas) dan **tidak lagi digunakan** untuk versi sistem saat ini. Checkpoint model saat ini dilatih menggunakan pipeline resmi Ultralytics di Kaggle. Jangan menjalankan skrip train lama kecuali diinstruksikan lain.


## 📁 Struktur Proyek

```
├── configs/config.py          # Konfigurasi terpusat
├── model/                     # Model & data pipeline
│   ├── preprocessing.py       # Load, letterbox, normalize
│   ├── augmentation.py        # Training augmentation
│   ├── dataset.py             # DentalDataset
│   ├── blocks.py              # ConvBnAct, C2f, SPPF
│   ├── backbone/resnet.py     # ResNet multi-scale
│   ├── neck/pan_fpn.py        # PAN-FPN fusion
│   ├── head/detect_head.py    # Decoupled head + DFL
│   ├── yolov8_resnet.py       # Full model assembly
│   ├── loss.py                # CIoU + BCE + DFL + TAL
│   └── scripts/               # train.py, evaluate.py
├── gradcam/                   # Explainability
│   ├── gradcam.py             # GradCAM & GradCAM++
│   ├── visualize.py           # Overlay, bbox, grid
│   └── inference.py           # DentalDetector pipeline
├── app/                       # Flask web application
│   ├── routes/                # Main, detection, chatbot
│   ├── services/              # Detection, Supabase, Gemini
│   ├── templates/             # 7 HTML pages
│   └── static/                # CSS, JavaScript
├── tests/                     # Unit tests
├── database/schema.sql        # Supabase table schema
├── run.py                     # Entry point
└── requirements.txt           # Dependencies
```

## 🛠️ Teknologi

| Kategori | Teknologi |
|----------|-----------|
| Deep Learning | PyTorch, TorchVision |
| Web Framework | Flask |
| Database | Supabase (PostgreSQL) |
| AI Chatbot | Google Gemini 2.5 Flash |
| Explainability | Grad-CAM, Grad-CAM++ |
| Computer Vision | OpenCV, Albumentations |
| Metodologi | TDSP (Team Data Science Process) |

## ⚠️ Disclaimer

Sistem ini dikembangkan untuk keperluan penelitian akademis (Tugas Akhir/Skripsi).
Hasil deteksi **bukan diagnosis medis resmi** dan tidak boleh digunakan sebagai pengganti
konsultasi dengan dokter gigi profesional.

## 📄 Lisensi

© 2026 — Tugas Akhir / Skripsi
