# Laporan Investigasi Migrasi Model ke Ultralytics YOLOv8 & Dukungan 31 Kelas

**Proyek:** Sistem Deteksi & Klasifikasi Penyakit Gigi Citra Panoramik (DentAI)  
**Tanggal Investigasi:** 4 Oktober 2026  
**Dokumen Referensi:** `docs/laporan_investigasi_migrasi_ultralytics.md`  

---

## 1. Latar Belakang & Tujuan Investigasi

Sistem sebelumnya dirancang menggunakan arsitektur PyTorch custom (`YOLOv8ResNet` di `model/yolov8_resnet.py`) dengan konfigurasi 3 kelas (*Dental Caries*, *Periapical Lesion*, *Impacted Tooth*). Namun, checkpoint hasil training dengan 5 varian backbone ResNet (`resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`) dihasilkan dari pipeline training resmi **Ultralytics YOLO** di Kaggle dengan dataset beranotasi **31 kelas**.

Kedua arsitektur memiliki struktur `state_dict` yang tidak kompatibel. Oleh karena itu, arsitektur diubah secara penuh menggunakan library resmi Ultralytics (`from ultralytics import YOLO`) untuk loading checkpoint dan inferensi, sekaligus menjadikan metadata `model.names` di dalam checkpoint sebagai sumber kebenaran tunggal (*single source of truth*) untuk label kelas di seluruh sistem.

Laporan ini mendokumentasikan hasil investigasi sistem sebelum penulisan kode implementasi.

---

## 2. Analisis Format Output `run_detection()` Saat Ini

Berdasarkan audit kode pada `app/services/detection_service.py` dan `gradcam/inference.py`:

### A. Struktur Respons Berhasil (`success: True`)
```python
{
    "success": True,
    "result_id": str,               # UUID 8 karakter (misal: "3f9a1b2c")
    "num_detections": int,          # Total jumlah deteksi yang lolos ambang batas
    "detections": [
        {
            "class_id": int,        # ID numerik kelas (0 sampai 30)
            "class_name": str,      # Nama label kelas (diambil dinamis dari model.names)
            "confidence": float,    # Skor probabilitas deteksi (0.00 s/d 1.00)
            "bbox": {
                "x1": float,        # Batas kiri kotak pembatas pada citra asli (pixel)
                "y1": float,        # Batas atas kotak pembatas pada citra asli (pixel)
                "x2": float,        # Batas kanan kotak pembatas pada citra asli (pixel)
                "y2": float         # Batas bawah kotak pembatas pada citra asli (pixel)
            }
        },
        ...
    ],
    "classes_found": List[str],     # List nama kelas unik yang ditemukan, misal: ["Caries", "Filling"]
    "inference_time": float,        # Waktu inferensi model dalam satuan detik (3 angka desimal)
    "saved_files": {                # Direktori penyimpanan visualisasi di server
        "visualization": str,       # Path berkas overlay Grad-CAM (result_gradcam.jpg)
        "comparison_grid": str,     # Path matriks komparasi multi-kelas (result_comparison.jpg)
        "detections": str           # Path citra dengan bounding box saja (result_detections.jpg)
    },
    "image_shape": [int, int]       # [tinggi, lebar] resolusi citra asli (H, W)
}
```

### B. Struktur Respons Gagal (`success: False`)
```python
{
    "success": False,
    "error": str,                   # Deskripsi pesan kegagalan/penyebab exception
    "detections": []
}
```

---

## 3. Pemetaan Field JSON yang Dikonsumsi oleh Frontend & Alur Sistem

### A. Halaman Unggah & Pengiriman Form (`app/templates/detect.html`)
- Menggunakan form HTML standar (`POST /detect/run` dengan `multipart/form-data`).
- Parameter yang dikirim:
  - `image`: Berkas biner citra panoramik (JPG/PNG).
  - `gradcam`: Boolean string (`"true"` atau `"false"`).
  - *(Baru akan ditambahkan)* `backbone`: String nama varian backbone (contoh: `"resnet50"`).

### B. Pemrosesan di Route (`app/routes/detection.py`)
- Saat eksekusi `run_detection()` sukses:
  - `result["result_id"]`: Kunci identifikasi pemeriksaan.
  - `result["classes_found"]`: Disimpan ke basis data Supabase pada kolom `disease_class` (JSON string).
  - `result["detections"]`: Diekstrak bounding box dan skor keyakinan maksimum (`confidence_score`).
  - `result_gradcam.jpg`: Disimpan referensinya ke kolom `gradcam_image`.
  - `GeminiService.explain_detection(result)`: Mengonsumsi `num_detections`, `detections`, `classes_found`, dan `inference_time` untuk menghasilkan analisis naratif klinis.
  - User dialihkan (*redirect*) ke `/detect/result/<result_id>`.
- Jika request datang via AJAX/API (`is_json` atau `X-Requested-With: XMLHttpRequest`):
  - Seluruh dictionary `result` langsung dikembalikan sebagai respons JSON.

### C. Halaman Hasil Pemeriksaan (`app/templates/result.html`)
- `result_id`: Ditampilkan pada badge referensi laporan dan digunakan untuk mengunduh/memuat gambar visualisasi:
  - `/detect/results/<result_id>/result_gradcam.jpg` (Overlay Heatmap Grad-CAM)
  - `/detect/results/<result_id>/result_detections.jpg` (Bounding Box deteksi)
  - `/detect/results/<result_id>/result_comparison.jpg` (Grid matriks multi-kelas)
- `record.disease_class`: Dihitung panjangnya (`{{ record.disease_class|length }}`) untuk total lesi teridentifikasi dan di-iterasi untuk daftar kartu patologi.
- `record.confidence_score`: Diformat sebagai persentase tingkat keyakinan tertinggi.
- `record.original_image`: Menampilkan nama spesimen berkas.
- `record.gemini_analysis`: Merender penjelasan medis interaktif dari model bahasa besar (LLM).

---

## 4. Struktur Arsitektur Checkpoint Kaggle & Index Layer

Berdasarkan inspeksi langsung pada metadata konfigurasi arsitektur di dalam checkpoint nyata (`model/checkpoints/best_resnet50.pt` atribut `yaml`), berikut adalah urutan lapisan arsitektur hasil training Ultralytics di Kaggle (`/kaggle/working/model_cfg/yolov8m-resnet50.yaml`):

- **Jumlah Kelas (`nc`):** 31
- **Varian Skala:** `m` (Medium)
- **Urutan Layer:**

| Index | Modul | Input Sumber | Keterangan & Dimensi Fitur |
| :---: | :--- | :---: | :--- |
| **0** | `TorchVision` | `-1` | Backbone ResNet-50 (ImageNet Pretrained, out: 2048 channel) |
| **1** | `Index` | `0` | Stage 1 ekstraksi fitur (out: 512 channel) |
| **2** | `Index` | `0` | Stage 2 ekstraksi fitur (out: 1024 channel) |
| **3** | `Index` | `0` | Stage 3 ekstraksi fitur (out: 2048 channel) |
| **4** | `SPPF` | `-1` | **Spatial Pyramid Pooling Fast** (out: 1024) — **Target Grad-CAM** |
| **5** | `nn.Upsample` | `-1` | Upsampling 2x (Neck top-down) |
| **6** | `Concat` | `[-1, 2]` | Penggabungan layer 5 dan layer 2 |
| **7** | `C2f` | `-1` | Blok konvolusi C2f (out: 512 channel) |
| **8** | `nn.Upsample` | `-1` | Upsampling 2x (Neck top-down) |
| **9** | `Concat` | `[-1, 1]` | Penggabungan layer 8 dan layer 1 |
| **10** | `C2f` | `-1` | Blok C2f (out: 256 channel) -> **P3 feature level** |
| **11** | `Conv` | `-1` | Downsample conv stride 2 (Neck bottom-up) |
| **12** | `Concat` | `[-1, 7]` | Penggabungan layer 11 dan layer 7 |
| **13** | `C2f` | `-1` | Blok C2f (out: 512 channel) -> **P4 feature level** |
| **14** | `Conv` | `-1` | Downsample conv stride 2 (Neck bottom-up) |
| **15** | `Concat` | `[-1, 4]` | Penggabungan layer 14 dan layer 4 |
| **16** | `C2f` | `-1` | Blok C2f (out: 1024 channel) -> **P5 feature level** |
| **17** | `Detect` | `[10, 13, 16]` | **Detection Head** (3 skala, 31 kelas) |

### Verifikasi Modul SPPF di Seluruh 5 Varian Checkpoint
Hasil inspeksi programmatic terhadap 5 file checkpoint di folder `model/checkpoints/`:
- `best_resnet18.pt`: Layer index 4 = `SPPF`
- `best_resnet34.pt`: Layer index 4 = `SPPF`
- `best_resnet50.pt`: Layer index 4 = `SPPF`
- `best_resnet101.pt`: Layer index 4 = `SPPF`
- `best_resnet152.pt`: Layer index 4 = `SPPF`

Semua model memiliki layer `SPPF` pada index 4 dan dapat dideteksi secara dinamis menggunakan pemeriksaan tipe `isinstance(module, SPPF)` dari `ultralytics.nn.modules.block`.

---

## 5. Metadata Label Kelas (31 Kelas Asli Checkpoint)

Daftar kelas yang tersimpan dalam atribut `model.names`:
```python
{
    0: 'Caries',
    1: 'Crown',
    2: 'Filling',
    3: 'Implant',
    4: 'Malaligned',
    5: 'Mandibular Canal',
    6: 'Missing teeth',
    7: 'Periapical lesion',
    8: 'Retained root',
    9: 'Root Canal Treatment',
    10: 'Root Piece',
    11: 'impacted tooth',
    12: 'maxillary sinus',
    13: 'Bone Loss',
    14: 'Fracture teeth',
    15: 'Permanent Teeth',
    16: 'Supra Eruption',
    17: 'TAD',
    18: 'abutment',
    19: 'attrition',
    20: 'bone defect',
    21: 'gingival former',
    22: 'metal band',
    23: 'orthodontic brackets',
    24: 'permanent retainer',
    25: 'post - core',
    26: 'plating',
    27: 'wire',
    28: 'Cyst',
    29: 'Root resorption',
    30: 'Primary teeth'
}
```

---

## 6. Inventarisasi Teks Hardcoded 3 Penyakit (Terkait Tugas 6)

Berikut adalah daftar lokasi kode dan antarmuka yang masih mencantumkan teks 3 penyakit secara statis:

1. **`app/templates/detect.html`**
   - Baris 14–15: Teks subheader *"karies gigi, lesi periapikal, dan gigi impaksi"*.
   - Baris 72–74: Metrik card *"Target Patologi: Dental Caries, Periapical Lesion, dan Impacted Tooth"*.
2. **`app/templates/index.html`**
   - Baris 47–69: 3 kartu kategori patologi utama (Dental Caries, Periapical Lesion, Impacted Tooth).
3. **`app/templates/result.html`**
   - Baris 110–155: Percabangan logika kondisi `if cls_name == 'Dental Caries'` dsb. (sudah memiliki fallback `else`).
4. **`app/templates/history.html`**
   - Baris 115–123: Pemetaan warna badge patologi `badge-caries`, `badge-periapical`, `badge-impacted` (sudah memiliki fallback `else`).
5. **`app/templates/chatbot.html`**
   - Baris 43: Contoh prompt *"Penjelasan patologi Dental Caries, Periapical Lesion, dan Impacted Tooth"*.
6. **`app/templates/about.html`**
   - Baris 57: Teks penjelasan *"karies atau lesi"*.
7. **`app/services/gemini_service.py`**
   - Baris 17–35 (`DENTAL_SYSTEM_PROMPT`): Prompt yang menginstruksikan Gemini tentang 3 penyakit spesifik.
   - Baris 211–217 (`_fallback_response`): Template respons fallback manual untuk 3 penyakit.

---

## 7. Rencana Kerja Implementasi (Tugas 1 s/d 7)

1. **Tugas 1:** Ubah `app/services/detection_service.py` untuk mengadopsi `ultralytics.YOLO`, cache multi-model berbasis dictionary (`Dict[str, YOLO]`), implementasikan `get_detector(backbone_name: str)`, inferensi via `model.predict()`, ekstraksi format JSON yang identik, dan label dinamis via `model.names`.
2. **Tugas 2:** Implementasikan `UltralyticsGradCAM` di `gradcam/gradcam.py` & `gradcam/inference.py` yang mendeteksi modul `SPPF` secara dinamis dengan hook forward/backward serta mempertahankan fungsi visualisasi overlay.
3. **Tugas 3:** Perbarui `configs/config.py` (`AVAILABLE_BACKBONES = ["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"]`, hapus konstanta statis `NUM_CLASSES`, pastikan `CHECKPOINTS_DIR.mkdir()`).
4. **Tugas 4:** Modifikasi `app/routes/detection.py` untuk menerima & memvalidasi parameter `backbone` serta menambahkan endpoint baru `GET /detect/available-backbones`.
5. **Tugas 5:** Tambahkan dropdown pemilihan backbone di `app/templates/detect.html` dengan inisialisasi async melalui endpoint `available-backbones`.
6. **Tugas 6:** Konsultasi dan konfirmasi perubahan teks hardcoded pada antarmuka.
7. **Tugas 7:** Perbarui `README.md` dengan deskripsi sistem 31 kelas, petunjuk checkpoint, dan penandaan deprecation pada skrip training lama.
