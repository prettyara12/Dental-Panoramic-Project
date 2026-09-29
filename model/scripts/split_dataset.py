# ============================================================
# model/scripts/split_dataset.py
# Script untuk membagi dataset ke train/val/test (70:15:15)
# dengan stratified split berdasarkan kelas dominan per citra.
# ============================================================

import shutil
import argparse
import sys
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Tambahkan root project ke sys.path agar bisa import configs
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from configs.config import (
    RAW_IMAGES_DIR, RAW_LABELS_DIR,
    TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR,
    VAL_IMAGES_DIR, VAL_LABELS_DIR,
    TEST_IMAGES_DIR, TEST_LABELS_DIR,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    CLASS_NAMES, NUM_CLASSES,
)


# Ekstensi file citra yang didukung
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_samples(
    images_dir: Path,
    labels_dir: Path,
) -> List[Tuple[Path, Path, int]]:
    """
    Kumpulkan semua pasangan file citra + label.
    Tentukan kelas dominan per citra (untuk stratified split).

    Kelas dominan = kelas yang paling sering muncul di file label citra tersebut.
    Jika citra tidak punya label, dianggap sebagai kelas khusus (-1).

    Args:
        images_dir: Direktori citra.
        labels_dir: Direktori label.

    Returns:
        List of (image_path, label_path, dominant_class_id).
    """
    samples = []
    image_files = []

    for ext in IMAGE_EXTENSIONS:
        image_files.extend(images_dir.glob(f"*{ext}"))
        image_files.extend(images_dir.glob(f"*{ext.upper()}"))

    image_files = sorted(set(image_files))

    if len(image_files) == 0:
        raise RuntimeError(
            f"Tidak ditemukan file citra di: {images_dir}\n"
            f"Pastikan dataset sudah di-download dan ditempatkan di folder tersebut."
        )

    for img_path in image_files:
        label_path = labels_dir / f"{img_path.stem}.txt"

        # Tentukan kelas dominan
        dominant_class = -1  # Default: no label
        if label_path.exists():
            class_counts = Counter()
            with open(label_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) >= 5:
                        try:
                            class_id = int(parts[0])
                            if 0 <= class_id < NUM_CLASSES:
                                class_counts[class_id] += 1
                        except ValueError:
                            continue

            if class_counts:
                dominant_class = class_counts.most_common(1)[0][0]

        samples.append((img_path, label_path, dominant_class))

    return samples


def stratified_split(
    samples: List[Tuple[Path, Path, int]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[List, List, List]:
    """
    Bagi dataset secara stratified berdasarkan kelas dominan.

    Args:
        samples: List of (image_path, label_path, dominant_class).
        train_ratio: Proporsi training set.
        val_ratio: Proporsi validation set.
        test_ratio: Proporsi test set.
        random_seed: Seed untuk reproducibility.

    Returns:
        Tuple (train_samples, val_samples, test_samples).
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        f"Rasio harus berjumlah 1.0, got {train_ratio + val_ratio + test_ratio}"

    # Extract kelas dominan untuk stratifikasi
    stratify_labels = [s[2] for s in samples]

    # Split pertama: train vs (val + test)
    val_test_ratio = val_ratio + test_ratio
    train_samples, valtest_samples, _, valtest_labels = train_test_split(
        samples,
        stratify_labels,
        test_size=val_test_ratio,
        random_state=random_seed,
        stratify=stratify_labels,
    )

    # Split kedua: val vs test (dari sisa)
    # Rasio test relatif terhadap (val + test)
    test_relative_ratio = test_ratio / val_test_ratio
    val_samples, test_samples = train_test_split(
        valtest_samples,
        test_size=test_relative_ratio,
        random_state=random_seed,
        stratify=valtest_labels,
    )

    return train_samples, val_samples, test_samples


def copy_files(
    samples: List[Tuple[Path, Path, int]],
    dest_images_dir: Path,
    dest_labels_dir: Path,
    desc: str = "Copying",
) -> None:
    """
    Salin file citra dan label ke direktori tujuan.

    Args:
        samples: List of (image_path, label_path, dominant_class).
        dest_images_dir: Direktori tujuan citra.
        dest_labels_dir: Direktori tujuan label.
        desc: Deskripsi untuk progress bar.
    """
    dest_images_dir.mkdir(parents=True, exist_ok=True)
    dest_labels_dir.mkdir(parents=True, exist_ok=True)

    for img_path, label_path, _ in tqdm(samples, desc=desc, unit="file"):
        # Salin citra
        shutil.copy2(img_path, dest_images_dir / img_path.name)

        # Salin label (jika ada)
        if label_path.exists():
            shutil.copy2(label_path, dest_labels_dir / label_path.name)


def count_class_distribution(
    samples: List[Tuple[Path, Path, int]],
) -> Dict[str, int]:
    """
    Hitung distribusi kelas (jumlah anotasi bounding box per kelas).

    Args:
        samples: List of (image_path, label_path, dominant_class).

    Returns:
        Dictionary {class_name: count}.
    """
    distribution = defaultdict(int)

    for _, label_path, _ in samples:
        if not label_path.exists():
            continue
        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    try:
                        class_id = int(parts[0])
                        if 0 <= class_id < NUM_CLASSES:
                            distribution[CLASS_NAMES[class_id]] += 1
                    except ValueError:
                        continue

    return dict(distribution)


def print_report(
    train_samples: List,
    val_samples: List,
    test_samples: List,
) -> None:
    """Cetak laporan distribusi split."""
    print("\n" + "=" * 70)
    print("LAPORAN SPLIT DATASET")
    print("=" * 70)

    # Distribusi per split
    splits = {
        "Train": train_samples,
        "Val": val_samples,
        "Test": test_samples,
    }

    total_images = len(train_samples) + len(val_samples) + len(test_samples)

    print(f"\n{'Split':<10} {'Jumlah Citra':>15} {'Persentase':>12}")
    print("-" * 40)
    for name, samples in splits.items():
        pct = len(samples) / total_images * 100
        print(f"{name:<10} {len(samples):>15,} {pct:>11.1f}%")
    print("-" * 40)
    print(f"{'Total':<10} {total_images:>15,} {'100.0%':>12}")

    # Distribusi kelas per split
    print(f"\n{'Kelas':<20}", end="")
    for name in splits:
        print(f" {name:>10}", end="")
    print(f" {'Total':>10}")
    print("-" * 60)

    class_totals = defaultdict(int)
    split_distributions = {}
    for name, samples in splits.items():
        dist = count_class_distribution(samples)
        split_distributions[name] = dist
        for cls, count in dist.items():
            class_totals[cls] += count

    for cls in CLASS_NAMES:
        print(f"{cls:<20}", end="")
        for name in splits:
            count = split_distributions[name].get(cls, 0)
            print(f" {count:>10,}", end="")
        print(f" {class_totals.get(cls, 0):>10,}")

    print("-" * 60)
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Split dataset dental X-ray ke train/val/test (70:15:15, stratified)"
    )
    parser.add_argument(
        "--images-dir", type=str, default=str(RAW_IMAGES_DIR),
        help=f"Direktori citra sumber (default: {RAW_IMAGES_DIR})"
    )
    parser.add_argument(
        "--labels-dir", type=str, default=str(RAW_LABELS_DIR),
        help=f"Direktori label sumber (default: {RAW_LABELS_DIR})"
    )
    parser.add_argument(
        "--train-ratio", type=float, default=TRAIN_RATIO,
        help=f"Rasio training set (default: {TRAIN_RATIO})"
    )
    parser.add_argument(
        "--val-ratio", type=float, default=VAL_RATIO,
        help=f"Rasio validation set (default: {VAL_RATIO})"
    )
    parser.add_argument(
        "--test-ratio", type=float, default=TEST_RATIO,
        help=f"Rasio test set (default: {TEST_RATIO})"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed untuk reproducibility (default: 42)"
    )
    parser.add_argument(
        "--clean", action="store_true",
        help="Hapus folder splits yang ada sebelum membuat baru"
    )

    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)

    print("=" * 70)
    print("SPLIT DATASET — Dental Panoramic X-Ray")
    print("=" * 70)
    print(f"Sumber citra  : {images_dir}")
    print(f"Sumber label  : {labels_dir}")
    print(f"Rasio split   : {args.train_ratio:.0%} / {args.val_ratio:.0%} / {args.test_ratio:.0%}")
    print(f"Random seed   : {args.seed}")

    # Bersihkan folder splits jika diminta
    if args.clean:
        for d in [TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR,
                   VAL_IMAGES_DIR, VAL_LABELS_DIR,
                   TEST_IMAGES_DIR, TEST_LABELS_DIR]:
            if d.exists():
                shutil.rmtree(d)
                print(f"[CLEAN] Dihapus: {d}")

    # 1. Kumpulkan semua sample
    print("\n[1/3] Mengumpulkan file citra & label...")
    samples = collect_samples(images_dir, labels_dir)
    print(f"      Ditemukan {len(samples):,} pasangan citra-label")

    # 2. Stratified split
    print("[2/3] Membagi dataset (stratified)...")
    train_samples, val_samples, test_samples = stratified_split(
        samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.seed,
    )

    # 3. Salin file
    print("[3/3] Menyalin file ke direktori split...")
    copy_files(train_samples, TRAIN_IMAGES_DIR, TRAIN_LABELS_DIR, desc="  Train")
    copy_files(val_samples, VAL_IMAGES_DIR, VAL_LABELS_DIR, desc="  Val  ")
    copy_files(test_samples, TEST_IMAGES_DIR, TEST_LABELS_DIR, desc="  Test ")

    # Laporan
    print_report(train_samples, val_samples, test_samples)

    print("Split dataset selesai!")
    print(f"  Train : {TRAIN_IMAGES_DIR}")
    print(f"  Val   : {VAL_IMAGES_DIR}")
    print(f"  Test  : {TEST_IMAGES_DIR}")


if __name__ == "__main__":
    main()
