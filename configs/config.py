# ============================================================
# configs/config.py
# Centralized configuration untuk seluruh proyek
# ============================================================

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# ----- Root Project -----
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ----- Dataset Paths -----
DATASET_ROOT = Path(os.getenv("DATASET_ROOT", PROJECT_ROOT / "dataset"))
RAW_IMAGES_DIR = DATASET_ROOT / "raw" / "images"
RAW_LABELS_DIR = DATASET_ROOT / "raw" / "labels"
PROCESSED_IMAGES_DIR = DATASET_ROOT / "processed" / "images"
PROCESSED_LABELS_DIR = DATASET_ROOT / "processed" / "labels"
SPLITS_DIR = DATASET_ROOT / "splits"
TRAIN_IMAGES_DIR = SPLITS_DIR / "train" / "images"
TRAIN_LABELS_DIR = SPLITS_DIR / "train" / "labels"
VAL_IMAGES_DIR = SPLITS_DIR / "val" / "images"
VAL_LABELS_DIR = SPLITS_DIR / "val" / "labels"
TEST_IMAGES_DIR = SPLITS_DIR / "test" / "images"
TEST_LABELS_DIR = SPLITS_DIR / "test" / "labels"

# ----- Ground Truth Label Search Dirs -----
GROUND_TRUTH_SEARCH_DIRS = [
    DATASET_ROOT / "labels",
    RAW_LABELS_DIR,
    PROCESSED_LABELS_DIR,
    TEST_LABELS_DIR,
    VAL_LABELS_DIR,
    TRAIN_LABELS_DIR,
    PROJECT_ROOT / "assets" / "labels",
]

# ----- Model Paths -----

CHECKPOINTS_DIR = PROJECT_ROOT / "model" / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = PROJECT_ROOT / "model" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ----- Kelas Penyakit -----
# NUM_CLASSES dan CLASS_NAMES statis (hardcoded 3 kelas) dinonaktifkan.
# Jumlah dan label kelas sekarang bersifat dinamis dan diambil langsung dari atribut `model.names`
# pada checkpoint Ultralytics (.pt) saat model di-load (sumber kebenaran tunggal 31 kelas).
NUM_CLASSES = None  # Dinonaktifkan: jumlah kelas sekarang dinamis via model.names
CLASS_NAMES = None  # Dinonaktifkan: label kelas sekarang dinamis via model.names

# ----- Preprocessing -----
IMG_SIZE = 640                   # Input size untuk YOLOv8
LETTERBOX_COLOR = (114, 114, 114)  # Warna padding (abu-abu)
PIXEL_MEAN = [0.0, 0.0, 0.0]    # Normalisasi mean (0-1 range, no centering)
PIXEL_STD = [1.0, 1.0, 1.0]     # Normalisasi std (0-1 range, no centering)

# ----- Augmentasi (hanya saat training) -----
AUGMENTATION = {
    "horizontal_flip_p": 0.5,
    "rotation_limit": 15,
    "rotation_p": 0.5,
    "brightness_limit": 0.2,
    "contrast_limit": 0.2,
    "brightness_contrast_p": 0.5,
    "gauss_noise_var_limit": (10.0, 50.0),
    "gauss_noise_p": 0.3,
}

# ----- Training Hyperparameters -----
BATCH_SIZE = 16
NUM_WORKERS = 4
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.0005
MOMENTUM = 0.937
EPOCHS = 100
WARMUP_EPOCHS = 3
PATIENCE = 20                    # Early stopping patience

# ----- Dataset Split Ratio -----
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ----- Backbone Variants -----
AVAILABLE_BACKBONES = ["resnet50"]
DEFAULT_BACKBONE = "resnet50"

# ----- Evaluation -----
IOU_THRESHOLDS = {
    "map50": 0.50,
    "map50_95": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
}
CONFIDENCE_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45

# ----- Flask App -----
FLASK_SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
# Jika berjalan di serverless (misal Vercel dengan read-only filesystem), gunakan /tmp
if os.getenv("VERCEL") or os.getenv("SERVERLESS"):
    UPLOAD_FOLDER = Path("/tmp") / "uploads"
else:
    UPLOAD_FOLDER = PROJECT_ROOT / "app" / "static" / "uploads"
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

# ----- Supabase -----
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

# ----- Gemini AI -----
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")
GEMINI_MODEL = GEMINI_MODEL_NAME  # Alias untuk backward compatibility

# ----- Email (SMTP) untuk Lupa Kata Sandi -----
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_USE_TLS = os.getenv("SMTP_USE_TLS", "true").lower() == "true"
MAIL_SENDER = os.getenv("MAIL_SENDER", "") or SMTP_USERNAME
# URL publik aplikasi untuk tautan di email (misal: https://dentai.tiarapretty.my.id).
# Jika kosong, diambil dari URL permintaan saat ini.
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "").rstrip("/")
# Email Administrator untuk tombol "Hubungi Admin" di halaman Lupa Kata Sandi
ADMIN_CONTACT_EMAIL = os.getenv("ADMIN_CONTACT_EMAIL", "") or MAIL_SENDER
PASSWORD_RESET_TOKEN_MAX_AGE = int(os.getenv("PASSWORD_RESET_TOKEN_MAX_AGE", "3600"))  # detik (1 jam)

# ----- Grad-CAM -----
GRADCAM_COLORMAP = "jet"        # Colormap: merah = tinggi, biru = rendah
GRADCAM_ALPHA = 0.5             # Transparansi overlay


def ensure_dirs():
    """Buat semua direktori yang diperlukan jika belum ada."""
    dirs = [
        RAW_IMAGES_DIR, RAW_LABELS_DIR,
        PROCESSED_IMAGES_DIR, PROCESSED_LABELS_DIR,
        TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR,
        VAL_IMAGES_DIR, VAL_LABELS_DIR,
        TEST_IMAGES_DIR, TEST_LABELS_DIR,
        CHECKPOINTS_DIR, RESULTS_DIR,
        UPLOAD_FOLDER,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    ensure_dirs()
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Dataset root : {DATASET_ROOT}")
    print(f"Classes      : {CLASS_NAMES}")
    print(f"Image size   : {IMG_SIZE}x{IMG_SIZE}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Backbone     : {DEFAULT_BACKBONE}")
    print("Semua direktori berhasil dibuat.")
