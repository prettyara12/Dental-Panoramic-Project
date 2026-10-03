# Laporan Review Arsitektur Model & Pipeline Inferensi

**Proyek:** Sistem Deteksi & Klasifikasi Penyakit Gigi Citra Panoramik (DentAI)  
**Tanggal Audit:** 3 Oktober 2026  
**Lokasi File:** `docs/laporan_review_arsitektur_model.md`  

---

## Ringkasan Eksekutif

Laporan ini menyajikan hasil investigasi mendalam terhadap arsitektur backend, mekanisme loading model, konfigurasi, antarmuka pengguna (UI/Routes), dan dependensi proyek.

| Aspek | Temuan Utama | Status |
| :--- | :--- | :--- |
| **Mekanisme Pemuatan Model** | Menggunakan arsitektur PyTorch custom (`YOLOv8ResNet`), bukan `ultralytics.YOLO` | Custom Implementation |
| **Dukungan Multi-Backbone** | Kelas `YOLOv8ResNet` mendukung `resnet18`, `resnet34`, `resnet50`, `resnet101` | Siap di level modul |
| **Pemuatan Pretrained/Checkpoint** | Tidak ada fungsi bawaan seperti `.load_pretrained()`; memuat via `torch.load` eksternal | Eksternal via Service |
| **Konfigurasi** | Parameter model & path checkpoint masih bersifat statis (*hardcoded*) di `configs/config.py` | Perlu fleksibilitas |
| **Dukungan UI & Routes** | Belum ada fitur pemilihan backbone dari frontend / parameter form HTTP | Belum diimplementasikan |
| **Ketersediaan Checkpoint** | Folder `model/checkpoints/` belum ada / belum memiliki bobot hasil training (`.pt`/`.pth`) | Fallback bobot acak |
| **Dependensi Ultralytics** | Paket `ultralytics` terdaftar di `requirements.txt` namun tidak pernah diimpor | Redundan |

---

## 1. Backend — Cara Memuat Model

### Analisis
Backend inferensi dikelola melalui singleton service pada `app/services/detection_service.py` dengan pembungkus (*wrapper*) `DentalDetector` dari `gradcam/inference.py`.

Aplikasi **tidak menggunakan** library resmi Ultralytics (`from ultralytics import YOLO`), melainkan mengimpor factory function `build_model` dari modul custom `model/yolov8_resnet.py`.

### Cuplikan Kode Relevan

```python
# app/services/detection_service.py (Baris 24-25)
from model.yolov8_resnet import build_model
from gradcam.inference import DentalDetector

# app/services/detection_service.py (Baris 61-97)
def _load_model(self, checkpoint_path: Optional[str], backbone: str):
    """Load model dari checkpoint atau buat baru."""
    try:
        if checkpoint_path and Path(checkpoint_path).exists():
            # Load dari file checkpoint
            checkpoint = torch.load(
                checkpoint_path, map_location=self.device, weights_only=False
            )
            config = checkpoint.get("config", {})

            self.model = build_model(
                backbone_name=config.get("backbone", backbone),
                num_classes=config.get("num_classes", NUM_CLASSES),
                img_size=config.get("img_size", IMG_SIZE),
                pretrained=False,
                reg_max=config.get("reg_max", 16),
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[DetectionService] Model loaded dari: {checkpoint_path}")
        else:
            # Fallback jika file checkpoint belum ada
            self.model = build_model(
                backbone_name=backbone,
                num_classes=NUM_CLASSES,
                img_size=IMG_SIZE,
                pretrained=False,
            )
            print(f"[DetectionService] Model baru dibuat (backbone: {backbone})")
            print("[DetectionService] PERINGATAN: Model belum di-train!")

        self.detector = DentalDetector(
            model=self.model,
            device=self.device,
            conf_threshold=CONFIDENCE_THRESHOLD,
            nms_threshold=NMS_THRESHOLD,
        )
        self.is_loaded = True

    except Exception as e:
        print(f"[DetectionService] ERROR loading model: {e}")
```

Inisialisasi singleton terjadi pada baris 190–197:
```python
# app/services/detection_service.py (Baris 190-197)
@classmethod
def get_instance(cls) -> "DetectionService":
    """Dapatkan singleton instance."""
    if cls._instance is None:
        checkpoint = CHECKPOINTS_DIR / "best.pt"
        cls._instance = cls(
            checkpoint_path=str(checkpoint) if checkpoint.exists() else None,
        )
    return cls._instance
```

---

## 2. Arsitektur Model Custom

### Analisis Kelas `YOLOv8ResNet`
Model deteksi dirancang sebagai satu kesatuan `nn.Module` yang menggabungkan:
1. **Backbone**: `ResNetBackbone` (`model/backbone/resnet.py`)
2. **Neck**: `PANFPN` (`model/neck/pan_fpn.py`)
3. **Head**: `DetectionHead` dengan `DFL` (`model/head/detect_head.py`)

Kelas `YOLOv8ResNet` menerima parameter `backbone_name` untuk memilih keluarga varian ResNet. Varian yang telah didukung oleh pemetaan channel adalah:
- `resnet18`
- `resnet34`
- `resnet50`
- `resnet101`
*(Varian `resnet152` belum didaftarkan di dictionary `DEFAULT_NECK_CHANNELS` maupun `RESNET_CHANNELS`).*

### Signature Constructor

```python
# model/yolov8_resnet.py (Baris 54-64)
def __init__(
    self,
    backbone_name: str = "resnet50",
    num_classes: int = 3,
    img_size: int = 640,
    pretrained: bool = True,
    reg_max: int = 16,
    neck_channels: Optional[Tuple[int, int, int]] = None,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
):
```

### Mekanisme Pemuatan Bobot (*Pretrained Weights*)
- **Bobot Dasar ImageNet**: Dimuat secara otomatis saat inisialisasi backbone melalui `torchvision.models` (`weights="IMAGENET1K_V1"`) jika flag `pretrained=True`.
- **Bobot Deteksi / Checkpoint Training**: **Tidak ada method bawaan** seperti `.load_pretrained()` di dalam kelas `YOLOv8ResNet`. Penggunaannya mengandalkan pemanggilan eksternal `model.load_state_dict(checkpoint["model_state_dict"])`.
- **Helper YAML**: Tersedia fungsi utilitas `build_model_from_config(config_path: str)` pada baris 397–418 untuk memuat parameter model dari file konfigurasi YAML.

---

## 3. Konfigurasi (`configs/config.py`)

### Variabel Terkait Model
Pada file `configs/config.py`:

```python
# configs/config.py (Baris 30-33)
# ----- Model Paths -----
CHECKPOINTS_DIR = PROJECT_ROOT / "model" / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "model" / "results"

# configs/config.py (Baris 72-75)
# ----- Backbone Variants -----
AVAILABLE_BACKBONES = ["resnet18", "resnet34", "resnet50", "resnet101"]
DEFAULT_BACKBONE = "resnet50"
```

### Status Fleksibilitas Konfigurasi
- Nilai `DEFAULT_BACKBONE` dan `CHECKPOINTS_DIR` saat ini **masih hardcoded** (didefinisikan secara statis tanpa `os.getenv`).
- Berbeda dengan konfigurasi basis data dan port web (`DATASET_ROOT`, `FLASK_PORT`, `SUPABASE_URL`) yang membaca environment variable, varian model belum dapat diganti secara dinamis dari file `.env`.

---

## 4. Routes & UI Terkait Pemilihan Model

### Backend Route (`app/routes/detection.py`)
Endpoint deteksi `/detect/run` hanya membaca data citra dan flag Grad-CAM. Instance service yang dipanggil bersifat singleton statis:

```python
# app/routes/detection.py (Baris 98-105)
service = _get_detection_service()
with_gradcam = request.form.get("gradcam", "true").lower() == "true"

result = service.run_detection(
    image_path=str(filepath),
    with_gradcam=with_gradcam,
)
```

### Frontend UI (`app/templates/detect.html`)
Formulir HTML pada halaman deteksi hanya menyediakan:
1. Input file gambar (`<input type="file" name="image">`)
2. Checkbox toggle Grad-CAM (`<input type="checkbox" name="gradcam">`)

**Status:** **Belum ada** elemen antarmuka (seperti dropdown `<select>`, opsi radio, atau parameter form) yang memungkinkan pengguna memilih varian backbone sebelum inferensi dijalankan.

---

## 5. Checkpoint yang Sudah Ada

- **Pemeriksaan Direktori:** Direktori `model/checkpoints/` **belum ada di filesystem** dan belum terdapat file checkpoint berformat `.pt` maupun `.pth` di seluruh workspace.
- **Konsekuensi Operasional:** Saat server Flask dijalankan, `DetectionService` melakukan fallback ke model baru tanpa bobot (`pretrained=False`), sehingga deteksi saat ini menghasilkan prediksi acak (random weights).

---

## 6. Pemeriksaan Dependencies (`requirements.txt`)

Di dalam file `requirements.txt`:

```text
# requirements.txt (Baris 10-11)
# ----- YOLOv8 -----
ultralytics>=8.2.0
```

- **Temuan:** Paket `ultralytics` terdaftar dalam dependensi proyek.
- **Utilisasi:** Paket ini **tidak diimpor di file Python mana pun** di seluruh direktori proyek. Seluruh pipeline deteksi, loss function, augmentasi, dataset loader, dan inferensi dibangun secara mandiri di atas PyTorch.

---

## Kesimpulan

> **"Backend ini memakai custom model untuk loading model."**  
> Menggunakan arsitektur PyTorch custom `YOLOv8ResNet` yang memadukan ResNet torchvision, PAN-FPN neck kustom, dan decoupled anchor-free head. Library Ultralytics tidak digunakan dalam alur eksekusi aplikasi.

> **"Pemilihan varian backbone belum didukung di level kode saat ini."**  
> Meskipun struktur kelas `YOLOv8ResNet` telah dirancang modular dan siap menerima berbagai varian ResNet, integrasi vertikal pada `configs/config.py`, singleton `DetectionService`, Flask route `/detect/run`, dan template UI `detect.html` belum mengizinkan pergantian varian backbone secara dinamis.
