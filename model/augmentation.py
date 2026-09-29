# ============================================================
# model/augmentation.py
# Modul augmentasi data untuk training sesuai spesifikasi BAB 3:
#   - Horizontal flip
#   - Rotation (±15°)
#   - Brightness adjustment (±20%)
#   - Gaussian noise
# Menggunakan Albumentations untuk kompatibilitas bounding box.
# ============================================================

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from typing import Dict, Any, Optional


def get_train_augmentation(
    img_size: int = 640,
    horizontal_flip_p: float = 0.5,
    rotation_limit: int = 15,
    rotation_p: float = 0.5,
    brightness_limit: float = 0.2,
    contrast_limit: float = 0.2,
    brightness_contrast_p: float = 0.5,
    gauss_noise_var_limit: tuple = (10.0, 50.0),
    gauss_noise_p: float = 0.3,
) -> A.Compose:
    """
    Pipeline augmentasi untuk training dataset.

    Augmentasi sesuai spesifikasi BAB 3 skripsi:
    1. HorizontalFlip — membalik citra secara horizontal
    2. Rotate — rotasi acak ±rotation_limit derajat
    3. RandomBrightnessContrast — variasi kecerahan dan kontras
    4. GaussNoise — tambahkan noise Gaussian untuk robustness

    Bounding box otomatis di-transform mengikuti augmentasi citra.
    Format bounding box: YOLO (x_center, y_center, width, height) normalized.

    Args:
        img_size: Ukuran citra input (sudah di-letterbox).
        horizontal_flip_p: Probabilitas horizontal flip.
        rotation_limit: Batas rotasi dalam derajat (±).
        rotation_p: Probabilitas rotasi.
        brightness_limit: Batas variasi kecerahan (±).
        contrast_limit: Batas variasi kontras (±).
        brightness_contrast_p: Probabilitas brightness/contrast adjustment.
        gauss_noise_var_limit: Range variance untuk Gaussian noise.
        gauss_noise_p: Probabilitas Gaussian noise.

    Returns:
        Albumentations Compose pipeline.
    """
    return A.Compose(
        [
            A.HorizontalFlip(p=horizontal_flip_p),
            A.Rotate(
                limit=rotation_limit,
                p=rotation_p,
                border_mode=0,  # cv2.BORDER_CONSTANT
                value=(114, 114, 114),  # Padding color sama dengan letterbox
            ),
            A.RandomBrightnessContrast(
                brightness_limit=brightness_limit,
                contrast_limit=contrast_limit,
                p=brightness_contrast_p,
            ),
            A.GaussNoise(
                var_limit=gauss_noise_var_limit,
                p=gauss_noise_p,
            ),
        ],
        bbox_params=A.BboxParams(
            format="yolo",          # Format YOLO: x_center, y_center, w, h (normalized)
            label_fields=["class_labels"],
            min_visibility=0.3,     # Buang bbox yang <30% terlihat setelah augmentasi
            clip=True,              # Clip bbox ke batas citra
        ),
    )


def get_val_augmentation(img_size: int = 640) -> A.Compose:
    """
    Pipeline untuk validation/test — tanpa augmentasi.
    Hanya memastikan format bounding box konsisten.

    Args:
        img_size: Ukuran citra input.

    Returns:
        Albumentations Compose pipeline (no-op untuk citra).
    """
    return A.Compose(
        [],  # Tidak ada augmentasi
        bbox_params=A.BboxParams(
            format="yolo",
            label_fields=["class_labels"],
            min_visibility=0.0,
            clip=True,
        ),
    )


def apply_augmentation(
    image: np.ndarray,
    bboxes: np.ndarray,
    class_labels: np.ndarray,
    transform: A.Compose,
) -> Dict[str, Any]:
    """
    Terapkan pipeline augmentasi ke citra beserta bounding box.

    Args:
        image: Citra input (H, W, 3), dtype uint8 atau float32.
        bboxes: Bounding box format YOLO (N, 4), normalized [0, 1].
        class_labels: Label kelas per bbox (N,).
        transform: Pipeline Albumentations.

    Returns:
        Dictionary berisi:
        - "image": Citra setelah augmentasi.
        - "bboxes": Bounding box setelah augmentasi (M, 4).
                    M <= N karena bbox bisa hilang jika visibility < threshold.
        - "class_labels": Label kelas yang tersisa (M,).
    """
    # Konversi ke list untuk Albumentations
    bboxes_list = bboxes.tolist() if len(bboxes) > 0 else []
    labels_list = class_labels.tolist() if len(class_labels) > 0 else []

    result = transform(
        image=image,
        bboxes=bboxes_list,
        class_labels=labels_list,
    )

    # Konversi kembali ke numpy
    result["bboxes"] = np.array(result["bboxes"], dtype=np.float32).reshape(-1, 4)
    result["class_labels"] = np.array(result["class_labels"], dtype=np.int64)

    return result


def get_augmentation_from_config(config: dict, mode: str = "train") -> A.Compose:
    """
    Buat pipeline augmentasi dari dictionary konfigurasi.

    Args:
        config: Dictionary konfigurasi augmentasi (dari configs/config.py).
        mode: "train" untuk augmentasi penuh, "val"/"test" tanpa augmentasi.

    Returns:
        Albumentations Compose pipeline.
    """
    if mode == "train":
        return get_train_augmentation(
            horizontal_flip_p=config.get("horizontal_flip_p", 0.5),
            rotation_limit=config.get("rotation_limit", 15),
            rotation_p=config.get("rotation_p", 0.5),
            brightness_limit=config.get("brightness_limit", 0.2),
            contrast_limit=config.get("contrast_limit", 0.2),
            brightness_contrast_p=config.get("brightness_contrast_p", 0.5),
            gauss_noise_var_limit=tuple(config.get("gauss_noise_var_limit", (10.0, 50.0))),
            gauss_noise_p=config.get("gauss_noise_p", 0.3),
        )
    else:
        return get_val_augmentation()


if __name__ == "__main__":
    # Demo: buat contoh augmentasi
    print("=== Augmentasi Training ===")
    train_aug = get_train_augmentation()
    print(f"Transforms: {len(train_aug.transforms)} augmentasi aktif")
    for t in train_aug.transforms:
        print(f"  - {t.__class__.__name__}: p={t.p}")

    print("\n=== Augmentasi Validation ===")
    val_aug = get_val_augmentation()
    print(f"Transforms: {len(val_aug.transforms)} augmentasi aktif (no-op)")

    # Test dengan dummy data
    print("\n=== Test dengan Dummy Data ===")
    dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    dummy_bboxes = np.array([[0.5, 0.5, 0.2, 0.3]], dtype=np.float32)
    dummy_labels = np.array([0], dtype=np.int64)

    result = apply_augmentation(dummy_img, dummy_bboxes, dummy_labels, train_aug)
    print(f"  Image shape : {result['image'].shape}")
    print(f"  Bboxes      : {result['bboxes']}")
    print(f"  Labels      : {result['class_labels']}")
    print("Augmentasi berhasil!")
