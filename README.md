# 🦷 DentAI — Sistem Klasifikasi & Lokalisasi Penyakit Gigi

Sistem deteksi otomatis penyakit gigi dari citra panoramik X-ray menggunakan **YOLOv8** dengan backbone **ResNet**, **Grad-CAM** explainability, dan **Gemini AI** chatbot.

## 📋 Deskripsi

Proyek ini mengembangkan sistem berbasis deep learning untuk mengklasifikasi dan melokalisasi 3 jenis penyakit gigi:

| Penyakit | Deskripsi |
|----------|-----------|
| **Dental Caries** | Kerusakan struktur gigi oleh bakteri |
| **Periapical Lesion** | Infeksi di ujung akar gigi |
| **Impacted Tooth** | Gigi yang gagal erupsi ke posisi normal |

## 🏗️ Arsitektur

```
Input X-Ray → ResNet Backbone → PAN-FPN Neck → Detection Head → Detections
                    ↓
              Grad-CAM Hooks → Heatmap Overlay
                    ↓
              Gemini AI → Penjelasan Hasil
```

- **Backbone**: ResNet-18/34/50/101 (pretrained ImageNet)
- **Neck**: PAN-FPN dengan SPPF
- **Head**: Decoupled anchor-free + DFL (Distribution Focal Loss)
- **Loss**: CIoU + BCE + DFL + Task-Aligned Assigner
- **Explainability**: Grad-CAM & Grad-CAM++
- **Chatbot**: Google Gemini 2.5 Flash

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone / masuk ke direktori proyek
cd "Sistem Klasifikasi & Lokalisasi Penyakit Gigi"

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

### 3. Jalankan Web App

```bash
python run.py
```

Buka browser: **http://127.0.0.1:5000**

### 4. Training Model

```bash
# Siapkan dataset di dataset/splits/ (train/val/test)
python model/scripts/train.py --backbone resnet50 --epochs 100

# Evaluasi
python model/scripts/evaluate.py --checkpoint model/checkpoints/best.pt --save-results
```

### 5. Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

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
