# Dokumentasi Model Machine Learning

Dokumen ini menjelaskan model deteksi yang dipakai di produksi (checkpoint Ultralytics) beserta pipeline explainability Grad-CAM. Seluruh angka di bawah diekstrak langsung dari metadata checkpoint `model/checkpoints/best_resnet50.pt`.

---

## 1. Ringkasan

| Atribut | Nilai |
|---|---|
| Tugas | Deteksi objek (lokalisasi bounding box + klasifikasi) |
| Arsitektur | YOLOv8 skala **m** dengan backbone **ResNet-50** (TorchVision, bobot ImageNet `DEFAULT`) |
| Konfigurasi | `yolov8m-resnet50.yaml` (dibuat di Kaggle) |
| Jumlah kelas | **31** |
| Jumlah parameter | 42.293.293 |
| Ukuran input | 640 × 640 (letterbox) |
| Framework | Ultralytics 8.4.161 (pelatihan), 8.4.171 (runtime lokal) · PyTorch 2.7.1 CPU |
| Tanggal pelatihan | 24 September 2026 |
| Ukuran berkas | ± 85 MB |

Checkpoint lain yang tersedia untuk eksperimen: `best_resnet18.pt`, `best_resnet34.pt`, `best_resnet101.pt`, `best_resnet152.pt`. Aplikasi hanya mengaktifkan ResNet-50 (`AVAILABLE_BACKBONES = ["resnet50"]` di `configs/config.py`).

---

## 2. Arsitektur

```mermaid
flowchart LR
    IN["Citra OPG<br/>640×640×3"] --> TV["TorchVision ResNet-50<br/>(pretrained, fitur multi-skala)"]
    TV --> I6["Index 6 → C3<br/>512 ch, stride 8"]
    TV --> I7["Index 7 → C4<br/>1024 ch, stride 16"]
    TV --> I8["Index 8 → C5<br/>2048 ch, stride 32"]
    I8 --> SPPF["SPPF k=5<br/>1024 ch"]

    subgraph NECK["PAN-FPN Neck (C2f)"]
        SPPF --> U1["Upsample ×2"] --> C1["Concat C4 → C2f 512"]
        C1 --> U2["Upsample ×2"] --> C2["Concat C3 → C2f 256<br/>P3"]
        C2 --> D1["Conv 3×3 s2"] --> C3["Concat → C2f 512<br/>N4"]
        C3 --> D2["Conv 3×3 s2"] --> C4["Concat SPPF → C2f 1024<br/>N5"]
    end

    I6 --> C2
    I7 --> C1

    C2 --> DET["Detect Head (decoupled, DFL)<br/>31 kelas"]
    C3 --> DET
    C4 --> DET
    DET --> NMS["NMS<br/>conf 0.25 · IoU 0.45"]
    NMS --> OUT["Bounding box + kelas + confidence"]

    C2 -. "hook Grad-CAM (Neck P3)" .-> GC["Grad-CAM"]
```

Definisi YAML (diringkas dari checkpoint):

```yaml
nc: 31
scale: m          # depth 0.67, width 0.75, max_channels 768
backbone:
  - [-1, 1, TorchVision, [2048, resnet50, DEFAULT, True, 2, True]]
  - [0, 1, Index, [512, 6]]     # C3
  - [0, 1, Index, [1024, 7]]    # C4
  - [0, 1, Index, [2048, 8]]    # C5
  - [-1, 1, SPPF, [1024, 5]]
head:
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 2], 1, Concat, [1]]
  - [-1, 3, C2f, [512]]
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 1], 1, Concat, [1]]
  - [-1, 3, C2f, [256]]          # P3
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 7], 1, Concat, [1]]
  - [-1, 3, C2f, [512]]          # N4
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 3, C2f, [1024]]         # N5
  - [[10, 13, 16], 1, Detect, [nc]]
```

---

## 3. Daftar Kelas (urutan `model.names`)

| ID | Kelas | ID | Kelas | ID | Kelas |
|:--:|---|:--:|---|:--:|---|
| 0 | Caries | 11 | impacted tooth | 22 | metal band |
| 1 | Crown | 12 | maxillary sinus | 23 | orthodontic brackets |
| 2 | Filling | 13 | Bone Loss | 24 | permanent retainer |
| 3 | Implant | 14 | Fracture teeth | 25 | post - core |
| 4 | Malaligned | 15 | Permanent Teeth | 26 | plating |
| 5 | Mandibular Canal | 16 | Supra Eruption | 27 | wire |
| 6 | Missing teeth | 17 | TAD | 28 | Cyst |
| 7 | Periapical lesion | 18 | abutment | 29 | Root resorption |
| 8 | Retained root | 19 | attrition | 30 | Primary teeth |
| 9 | Root Canal Treatment | 20 | bone defect | | |
| 10 | Root Piece | 21 | gingival former | | |

`model.names` pada checkpoint adalah sumber kebenaran tunggal. Katalog klinis (nama Indonesia, kategori, deskripsi radiografis, citra referensi) ada di `app/services/class_catalog.py` dan dikelompokkan ke kategori seperti *Patologi & Periodontitis*, *Restorasi & Endodonti*, *Ortodonti & Piranti*, *Struktur Anatomis Normal*, *Implantologi & Bedah*, dan *Anomali & Erupsi Gigi*.

---

## 4. Konfigurasi Pelatihan

Diambil dari `train_args` checkpoint:

| Hyperparameter | Nilai |
|---|---|
| Epochs | 50 |
| Image size | 640 |
| Batch | 16 |
| Optimizer | `auto` (Ultralytics) |
| `lr0` / `lrf` | 0,01 / 0,01 |
| Momentum | 0,937 |
| Weight decay | 0,0005 |
| Warmup epochs | 3 |
| Early stopping patience | 30 |
| Pretrained | Ya (ImageNet) |
| Seed | 42 |
| Mosaic / close_mosaic | 1,0 / 10 epoch terakhir |
| Flip horizontal | 0,5 |
| Rotasi (`degrees`) | 0 |
| HSV value | 0,4 |
| Lingkungan | Kaggle Notebook (GPU) |

Dataset dikonfigurasi melalui `data.yaml` di Kaggle (format YOLO, split train/val). Konfigurasi lokal `configs/dataset.yaml` dan `model/configs/resnet*.yaml` adalah peninggalan fase awal (3 kelas) dan tidak dipakai untuk checkpoint ini.

---

## 5. Hasil Evaluasi (validasi, epoch terakhir)

| Metrik | Nilai |
|---|---|
| Precision (B) | **0,5394** |
| Recall (B) | **0,3863** |
| mAP@0.5 (B) | **0,3294** |
| mAP@0.5:0.95 (B) | **0,1697** |
| Val box loss | 1,7541 |
| Val cls loss | 0,9654 |
| Val DFL loss | 1,4898 |
| Fitness | 0,1697 |

Interpretasi:
- Nilai di atas adalah rata-rata dari 31 kelas. Pada dataset multi-kelas dengan jumlah sampel tidak seimbang, rata-rata ini biasanya tertarik turun oleh kelas bersampel sedikit; rincian per kelas perlu dihitung ulang dengan `model.val()` (lihat §8).
- Recall lebih rendah daripada precision: model cenderung **melewatkan** temuan daripada membuat temuan palsu. Ini alasan sistem diposisikan sebagai *second opinion*, bukan penapis tunggal.
- Untuk evaluasi per kelas dan confusion matrix, jalankan validasi Ultralytics pada data uji (lihat §8).

---

## 6. Pipeline Inferensi

```mermaid
flowchart LR
    A["Unggah JPG/PNG"] --> B["Validasi radiograf<br/>(HSV + Gemini Vision)"]
    B --> C["Ultralytics predict<br/>letterbox 640, pad abu 114,<br/>normalisasi 0 sampai 1"]
    C --> D["NMS per kelas<br/>conf ≥ 0.25, IoU 0.45"]
    D --> E["Rescale box ke resolusi asli"]
    E --> F["Grad-CAM per kelas terdeteksi"]
    F --> G["Visualisasi: bbox, overlay, heatmap,<br/>grid komparasi, ground truth"]
    G --> H["info.json + rekam Supabase"]
```

Implementasi: `app/services/detection_service.py` → `gradcam/inference.py::DentalDetector`.

---

## 7. Explainability: Grad-CAM

Implementasi `UltralyticsGradCAM` (`gradcam/gradcam.py`):

1. **Layer target**: dicari otomatis. Prioritas pertama adalah layer **Neck P3** (resolusi stride 8, masuk langsung ke Detect head) agar lokalisasi gigi lebih presisi; bila tidak ditemukan, *fallback* ke modul **SPPF**.
2. **Skor target**: dari tensor prediksi `(1, 4 + nc, anchors)`, diambil skor kelas. Mode per-kelas menjumlahkan skor seluruh *anchor* kelas tersebut yang ≥ 0,25 (atau skor maksimum bila tidak ada). Mode "semua" menjumlahkan seluruh anchor positif.
3. **Backward** ke layer target untuk memperoleh gradien dan aktivasi.
4. **Pembobotan elemen demi elemen** (gaya HiResCAM): `CAM = ReLU(Σ_c (∂y/∂A_c) ⊙ A_c)`; mempertahankan lokalisasi spasial deteksi objek.
5. **Interpolasi bilinear** ke ukuran input, normalisasi min-max ke [0, 1].
6. **Difusi Gaussian** (σ = maks(15, 4 % sisi terpendek)) agar gradasi panas menutupi struktur anatomi secara halus, lalu dinormalisasi ulang.
7. **Visualisasi**: colormap JET, alpha 0,5, disimpan sebagai heatmap murni dan overlay, per kelas maupun gabungan.

Varian `GradCAM` dan `GradCAMPlusPlus` klasik tetap tersedia untuk model PyTorch kustom (legacy).

---

## 8. Reproduksi & Evaluasi

Pelatihan (di Kaggle, ringkas):

```python
from ultralytics import YOLO
model = YOLO("yolov8m-resnet50.yaml")
model.train(data="data.yaml", epochs=50, imgsz=640, batch=16,
            patience=30, seed=42, pretrained=True)
```

Validasi checkpoint lokal (membutuhkan dataset berformat YOLO):

```python
from ultralytics import YOLO
model = YOLO("model/checkpoints/best_resnet50.pt")
metrics = model.val(data="path/ke/data.yaml", imgsz=640, conf=0.25, iou=0.45)
print(metrics.box.map50, metrics.box.map)
```

Membaca metadata checkpoint:

```python
import torch
ck = torch.load("model/checkpoints/best_resnet50.pt", map_location="cpu", weights_only=False)
print(ck["train_args"]); print(ck["train_metrics"]); print(ck["model"].names)
```

> `model/scripts/train.py` adalah skrip lama (PyTorch kustom, 3 kelas) dan **deprecated**. `model/scripts/evaluate.py` menghitung mAP, AP per kelas, precision/recall/F1, dan confusion matrix untuk model kustom tersebut.

---

## 9. Modul Riset Legacy (`model/`)

Implementasi YOLOv8-ResNet dari nol yang dibangun pada Fase 2 dan dipertahankan sebagai artefak riset serta untuk unit test:

| Berkas | Isi |
|---|---|
| `blocks.py` | `ConvBnAct`, `Bottleneck`, `C2f`, `SPPF`, `Concat` |
| `backbone/resnet.py` | `ResNetBackbone` multi-skala (C3, C4, C5) |
| `neck/pan_fpn.py` | `PANFPN` dengan SPPF pada C5 |
| `head/detect_head.py` | `DetectionHead` *decoupled* + `DFL` (reg_max 16) |
| `yolov8_resnet.py` | Perakitan `YOLOv8ResNet`, postprocess, NMS |
| `loss.py` | `YOLOv8Loss` (CIoU + BCE + DFL) + `TaskAlignedAssigner` |
| `preprocessing.py`, `augmentation.py` | Letterbox, normalisasi, Albumentations |
| `dataset.py`, `dataloader.py` | `DentalDataset` dan collate |

Lihat juga `docs/laporan_review_arsitektur_model.md` dan `docs/laporan_investigasi_migrasi_ultralytics.md` untuk latar migrasi ke Ultralytics.

## 10. Keterbatasan Model

- Performa pada perangkat rontgen, protokol akuisisi, atau populasi pasien di luar dataset pelatihan belum divalidasi.
- mAP@0.5 rata-rata 0,33 dan recall 0,39 menunjukkan sebagian temuan dapat terlewat; performa per kelas belum didokumentasikan.
- Grad-CAM menjelaskan area atensi model, bukan bukti kausal patologi.
- Inferensi CPU lebih lambat daripada GPU; Grad-CAM per kelas menambah waktu proses sebanding jumlah kelas terdeteksi.
