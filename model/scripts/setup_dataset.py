# ============================================================
# model/scripts/setup_dataset.py
# Script untuk setup dataset dari Kaggle:
#   "Dental X-Ray Panoramic Dataset" by Loki Silvres
#
# Dataset asli memiliki 16 kelas, kita hanya butuh 3:
#   0: Caries          → 0: Dental Caries
#   7: Periapical lesion → 1: Periapical Lesion
#  11: Impacted tooth   → 2: Impacted Tooth
#
# Script ini:
#   1. Ekstrak ZIP (jika belum)
#   2. Filter label → hanya kelas target
#   3. Remap class ID (0→0, 7→1, 11→2)
#   4. Copy images + labels ke dataset/splits/
#   5. Split train/val/test (70/15/15)
#
# Cara pakai:
#   python model/scripts/setup_dataset.py --zip "D:/Downloads/archive.zip"
#   python model/scripts/setup_dataset.py --source "D:/path/to/extracted"
# ============================================================

import argparse
import shutil
import random
import zipfile
from pathlib import Path
from collections import Counter

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import (
    PROJECT_ROOT, SPLITS_DIR,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    CLASS_NAMES,
)

# ===== Konfigurasi Mapping =====
# Class ID di dataset Kaggle → class ID di proyek kita
CLASS_MAPPING = {
    0: 0,   # Caries → Dental Caries
    7: 1,   # Periapical lesion → Periapical Lesion
    11: 2,  # Impacted tooth → Impacted Tooth
}

# Kelas yang akan diambil (ID di dataset asli)
TARGET_CLASSES = set(CLASS_MAPPING.keys())

DATASET_ROOT = PROJECT_ROOT / "dataset"


def extract_zip(zip_path: Path, extract_to: Path):
    """Ekstrak ZIP file."""
    print(f"[1/5] Mengekstrak {zip_path.name}...")
    extract_to.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        zf.extractall(str(extract_to))
    print(f"  Berhasil diekstrak ke: {extract_to}")


def find_dataset_dirs(source: Path):
    """Cari direktori images/ dan labels/ di dalam source."""
    # Cek berbagai kemungkinan struktur
    candidates = [
        source,
        source / "train",
        source / "data",
        source / "dataset",
    ]

    # Cari secara rekursif
    for img_dir in source.rglob("images"):
        label_dir = img_dir.parent / "labels"
        if label_dir.exists():
            return [(img_dir, label_dir)]

    # Cek split yang sudah ada (train/valid/test)
    splits_found = []
    for split_name in ["train", "valid", "val", "test"]:
        img_dir = source / split_name / "images"
        label_dir = source / split_name / "labels"
        if img_dir.exists() and label_dir.exists():
            splits_found.append((split_name, img_dir, label_dir))

    if splits_found:
        return splits_found

    print(f"  [WARNING] Tidak bisa menemukan images/ dan labels/ di {source}")
    print(f"  Isi direktori:")
    for p in sorted(source.iterdir()):
        print(f"    {'[DIR] ' if p.is_dir() else ''}{p.name}")
    return []


def filter_and_remap_label(label_path: Path) -> list:
    """
    Baca file label YOLO, filter kelas target, remap class ID.

    Format YOLO label: class_id x_center y_center width height
    Satu baris per objek.

    Returns:
        List of remapped label lines. Empty jika tidak ada kelas target.
    """
    remapped_lines = []

    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            cls_id = int(parts[0])

            if cls_id in TARGET_CLASSES:
                new_cls_id = CLASS_MAPPING[cls_id]
                # Ganti class ID, sisanya tetap
                new_line = f"{new_cls_id} {' '.join(parts[1:])}"
                remapped_lines.append(new_line)

    return remapped_lines


def process_dataset(source: Path):
    """Proses dataset: filter, remap, dan copy ke splits/."""

    print(f"\n[2/5] Mencari struktur dataset di: {source}")
    dirs = find_dataset_dirs(source)

    if not dirs:
        print("ERROR: Dataset tidak ditemukan!")
        return

    # Kumpulkan semua pasangan (image, label) yang valid
    all_pairs = []  # (image_path, remapped_labels)
    class_counts = Counter()

    print(f"\n[3/5] Memfilter dan meremap label...")

    # Handle different structures
    if isinstance(dirs[0], tuple) and len(dirs[0]) == 3:
        # Already split: (split_name, img_dir, label_dir)
        for split_name, img_dir, label_dir in dirs:
            print(f"  Split '{split_name}': {img_dir}")
            for img_path in sorted(img_dir.iterdir()):
                if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                    continue
                label_path = label_dir / (img_path.stem + '.txt')
                if not label_path.exists():
                    continue

                remapped = filter_and_remap_label(label_path)
                if remapped:  # Hanya ambil gambar yang punya kelas target
                    all_pairs.append((img_path, remapped))
                    for line in remapped:
                        cls_id = int(line.split()[0])
                        class_counts[cls_id] += 1
    elif isinstance(dirs[0], tuple) and len(dirs[0]) == 2:
        # Single dir: (img_dir, label_dir)
        img_dir, label_dir = dirs[0]
        print(f"  Images: {img_dir}")
        print(f"  Labels: {label_dir}")
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            label_path = label_dir / (img_path.stem + '.txt')
            if not label_path.exists():
                continue

            remapped = filter_and_remap_label(label_path)
            if remapped:
                all_pairs.append((img_path, remapped))
                for line in remapped:
                    cls_id = int(line.split()[0])
                    class_counts[cls_id] += 1

    print(f"\n  Total gambar dengan kelas target: {len(all_pairs)}")
    print(f"  Distribusi kelas:")
    for cls_id in sorted(class_counts.keys()):
        cls_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
        print(f"    {cls_id}: {cls_name} = {class_counts[cls_id]} objek")

    if len(all_pairs) == 0:
        print("\nERROR: Tidak ada gambar dengan kelas target!")
        return

    # Shuffle dan split
    print(f"\n[4/5] Splitting dataset ({TRAIN_RATIO}/{VAL_RATIO}/{TEST_RATIO})...")
    random.seed(42)
    random.shuffle(all_pairs)

    n = len(all_pairs)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    splits = {
        "train": all_pairs[:n_train],
        "val": all_pairs[n_train:n_train + n_val],
        "test": all_pairs[n_train + n_val:],
    }

    print(f"  train: {len(splits['train'])} gambar")
    print(f"  val  : {len(splits['val'])} gambar")
    print(f"  test : {len(splits['test'])} gambar")

    # Copy files
    print(f"\n[5/5] Menyalin file ke {SPLITS_DIR}...")

    for split_name, pairs in splits.items():
        img_dir = SPLITS_DIR / split_name / "images"
        lbl_dir = SPLITS_DIR / split_name / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path, remapped_labels in pairs:
            # Copy image
            dst_img = img_dir / img_path.name
            shutil.copy2(str(img_path), str(dst_img))

            # Write remapped label
            dst_lbl = lbl_dir / (img_path.stem + ".txt")
            with open(dst_lbl, 'w') as f:
                f.write('\n'.join(remapped_labels) + '\n')

        print(f"  {split_name}: {len(pairs)} files copied")

    print(f"\nDataset setup selesai!")
    print(f"Lokasi: {SPLITS_DIR}")


def main():
    parser = argparse.ArgumentParser(
        description="Setup dataset dari Kaggle Dental X-Ray Panoramic Dataset"
    )
    parser.add_argument(
        "--zip", type=str, default=None,
        help="Path ke file archive.zip dari Kaggle"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Path ke folder dataset yang sudah diekstrak"
    )

    args = parser.parse_args()

    print("=" * 60)
    print("Setup Dataset - Dental X-Ray Panoramic")
    print("=" * 60)
    print(f"Target kelas: {CLASS_NAMES}")
    print(f"Mapping: 0(Caries)->0, 7(Periapical)->1, 11(Impacted)->2")
    print("=" * 60)

    if args.zip:
        zip_path = Path(args.zip)
        if not zip_path.exists():
            print(f"ERROR: File tidak ditemukan: {zip_path}")
            return

        extract_dir = DATASET_ROOT / "raw"
        extract_zip(zip_path, extract_dir)
        source = extract_dir

    elif args.source:
        source = Path(args.source)
        if not source.exists():
            print(f"ERROR: Direktori tidak ditemukan: {source}")
            return

    else:
        # Coba auto-detect
        possible = [
            DATASET_ROOT / "raw",
            DATASET_ROOT,
            Path.home() / "Downloads" / "archive",
        ]
        source = None
        for p in possible:
            if p.exists():
                source = p
                break

        if source is None:
            print("Gunakan: python setup_dataset.py --zip <path/to/archive.zip>")
            print("    atau: python setup_dataset.py --source <path/to/extracted>")
            return

    process_dataset(source)


if __name__ == "__main__":
    main()
