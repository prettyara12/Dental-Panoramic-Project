# ============================================================
# model/dataset.py
# Custom PyTorch Dataset untuk format anotasi YOLO.
# Membaca pasangan images/*.jpg + labels/*.txt,
# mengaplikasikan preprocessing dan augmentasi.
# ============================================================

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

from model.preprocessing import load_image, letterbox, normalize
from model.augmentation import (
    get_train_augmentation,
    get_val_augmentation,
    apply_augmentation,
    get_augmentation_from_config,
)


# Mapping kelas
CLASS_NAMES = ["Dental Caries", "Periapical Lesion", "Impacted Tooth"]
NUM_CLASSES = 3


class DentalDataset(Dataset):
    """
    PyTorch Dataset untuk dental panoramic X-ray dengan anotasi YOLO.

    Struktur direktori yang diharapkan:
        images_dir/
            image_001.jpg
            image_002.png
            ...
        labels_dir/
            image_001.txt
            image_002.txt
            ...

    Format label YOLO (per baris):
        class_id x_center y_center width height
        (semua normalized 0-1)

    Dataset ini:
    1. Membaca citra dan label berpasangan
    2. Menerapkan letterbox resize ke img_size x img_size
    3. Menerapkan augmentasi (jika mode training)
    4. Normalisasi dan konversi ke tensor
    """

    # Ekstensi file citra yang didukung
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        img_size: int = 640,
        mode: str = "train",
        augmentation_config: Optional[dict] = None,
        letterbox_color: Tuple[int, int, int] = (114, 114, 114),
    ):
        """
        Args:
            images_dir: Path ke direktori citra.
            labels_dir: Path ke direktori label (.txt, format YOLO).
            img_size: Ukuran target (default 640).
            mode: "train" (dengan augmentasi), "val", atau "test" (tanpa augmentasi).
            augmentation_config: Dictionary konfigurasi augmentasi (opsional).
                                Jika None, pakai default.
            letterbox_color: Warna padding letterbox.
        """
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.img_size = img_size
        self.mode = mode
        self.letterbox_color = letterbox_color

        # Kumpulkan semua file citra
        self.image_files = self._collect_image_files()
        if len(self.image_files) == 0:
            raise RuntimeError(
                f"Tidak ditemukan file citra di: {self.images_dir}\n"
                f"Pastikan direktori berisi file .jpg/.png"
            )

        # Setup augmentasi
        if augmentation_config is not None:
            self.transform = get_augmentation_from_config(augmentation_config, mode)
        elif mode == "train":
            self.transform = get_train_augmentation(img_size=img_size)
        else:
            self.transform = get_val_augmentation(img_size=img_size)

    def _collect_image_files(self) -> List[Path]:
        """Kumpulkan dan sort semua file citra yang valid."""
        files = []
        for ext in self.IMAGE_EXTENSIONS:
            files.extend(self.images_dir.glob(f"*{ext}"))
            files.extend(self.images_dir.glob(f"*{ext.upper()}"))
        # Hapus duplikat dan sort
        files = sorted(set(files))
        return files

    def _get_label_path(self, image_path: Path) -> Path:
        """Dapatkan path file label yang sesuai dengan file citra."""
        return self.labels_dir / f"{image_path.stem}.txt"

    def _load_labels(self, label_path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parse file label YOLO.

        Format per baris: class_id x_center y_center width height

        Args:
            label_path: Path ke file label .txt.

        Returns:
            Tuple berisi:
            - bboxes: array (N, 4) format YOLO [x_center, y_center, w, h]
            - class_ids: array (N,) integer class IDs
        """
        bboxes = []
        class_ids = []

        if not label_path.exists():
            # Citra tanpa anotasi (background/negatif) — valid, tanpa bbox
            return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int64)

        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue  # Skip baris yang tidak valid

                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                # Validasi range (harus normalized 0-1)
                if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and
                        0 < width <= 1 and 0 < height <= 1):
                    continue  # Skip bbox invalid

                if not (0 <= class_id < NUM_CLASSES):
                    continue  # Skip kelas invalid

                bboxes.append([x_center, y_center, width, height])
                class_ids.append(class_id)

        if len(bboxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int64)

        return np.array(bboxes, dtype=np.float32), np.array(class_ids, dtype=np.int64)

    def _adjust_bboxes_for_letterbox(
        self,
        bboxes: np.ndarray,
        original_h: int,
        original_w: int,
        ratio: float,
        pad: Tuple[float, float],
    ) -> np.ndarray:
        """
        Sesuaikan bounding box YOLO setelah letterbox.

        Bounding box awalnya normalized terhadap ukuran citra asli.
        Setelah letterbox, perlu disesuaikan ke koordinat citra letterbox.

        Args:
            bboxes: Bounding box YOLO format (N, 4), normalized 0-1 terhadap asli.
            original_h: Tinggi citra asli.
            original_w: Lebar citra asli.
            ratio: Rasio scaling letterbox.
            pad: (pad_w, pad_h) padding letterbox.

        Returns:
            Bounding box adjusted, normalized 0-1 terhadap citra letterbox.
        """
        if len(bboxes) == 0:
            return bboxes

        bboxes = bboxes.copy()

        # Denormalize ke piksel asli
        x_center = bboxes[:, 0] * original_w
        y_center = bboxes[:, 1] * original_h
        w = bboxes[:, 2] * original_w
        h = bboxes[:, 3] * original_h

        # Apply scaling dan padding
        x_center = x_center * ratio + pad[0]
        y_center = y_center * ratio + pad[1]
        w = w * ratio
        h = h * ratio

        # Normalize ke citra letterbox (img_size x img_size)
        bboxes[:, 0] = x_center / self.img_size
        bboxes[:, 1] = y_center / self.img_size
        bboxes[:, 2] = w / self.img_size
        bboxes[:, 3] = h / self.img_size

        # Clip ke [0, 1]
        bboxes = np.clip(bboxes, 0.0, 1.0)

        return bboxes

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Ambil satu sample: citra + labels.

        Returns:
            Dictionary berisi:
            - "image": Tensor (3, img_size, img_size), float32, range [0, 1].
            - "bboxes": Tensor (N, 4), format YOLO normalized.
            - "class_ids": Tensor (N,), int64.
            - "image_path": String path file citra asli.
            - "original_shape": Tuple (H, W) citra asli.
            - "num_objects": Integer jumlah objek.
        """
        # 1. Load citra (RGB)
        image_path = self.image_files[idx]
        img = load_image(image_path)
        original_shape = img.shape[:2]  # (H, W)

        # 2. Load label
        label_path = self._get_label_path(image_path)
        bboxes, class_ids = self._load_labels(label_path)

        # 3. Letterbox resize
        img_lb, ratio, pad = letterbox(
            img,
            target_size=self.img_size,
            color=self.letterbox_color,
        )

        # 4. Sesuaikan bounding box ke koordinat letterbox
        bboxes = self._adjust_bboxes_for_letterbox(
            bboxes,
            original_h=original_shape[0],
            original_w=original_shape[1],
            ratio=ratio,
            pad=pad,
        )

        # 5. Augmentasi (hanya training)
        if len(bboxes) > 0:
            result = apply_augmentation(img_lb, bboxes, class_ids, self.transform)
            img_aug = result["image"]
            bboxes = result["bboxes"]
            class_ids = result["class_labels"]
        else:
            img_aug = img_lb

        # 6. Normalisasi 0-255 → 0-1
        img_norm = normalize(img_aug)

        # 7. HWC → CHW tensor
        img_tensor = np.ascontiguousarray(img_norm.transpose(2, 0, 1))
        img_tensor = torch.from_numpy(img_tensor).float()

        # Konversi labels ke tensor
        bboxes_tensor = torch.from_numpy(bboxes).float()
        class_ids_tensor = torch.from_numpy(class_ids).long()

        return {
            "image": img_tensor,
            "bboxes": bboxes_tensor,
            "class_ids": class_ids_tensor,
            "image_path": str(image_path),
            "original_shape": original_shape,
            "num_objects": len(class_ids),
        }

    def get_class_distribution(self) -> Dict[str, int]:
        """
        Hitung distribusi kelas di seluruh dataset.
        Berguna untuk verifikasi stratified split.

        Returns:
            Dictionary {class_name: count}
        """
        distribution = {name: 0 for name in CLASS_NAMES}
        for img_path in self.image_files:
            label_path = self._get_label_path(img_path)
            _, class_ids = self._load_labels(label_path)
            for cid in class_ids:
                distribution[CLASS_NAMES[cid]] += 1
        return distribution

    def __repr__(self) -> str:
        return (
            f"DentalDataset(\n"
            f"  images_dir={self.images_dir},\n"
            f"  labels_dir={self.labels_dir},\n"
            f"  num_samples={len(self)},\n"
            f"  img_size={self.img_size},\n"
            f"  mode={self.mode}\n"
            f")"
        )


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function untuk DataLoader.

    Karena setiap citra memiliki jumlah bounding box yang berbeda,
    kita tidak bisa stack langsung. Solusi:
    - Images: stack menjadi (B, 3, H, W)
    - Bboxes & class_ids: simpan sebagai list of tensors
    - Tambahkan batch_idx per bbox untuk identifikasi

    Args:
        batch: List of dictionaries dari DentalDataset.__getitem__().

    Returns:
        Dictionary berisi:
        - "images": Tensor (B, 3, H, W).
        - "targets": Tensor (total_bboxes, 6) dengan kolom
                     [batch_idx, class_id, x_center, y_center, w, h].
        - "image_paths": List[str].
        - "original_shapes": List[Tuple].
        - "num_objects": List[int].
    """
    images = torch.stack([item["image"] for item in batch])

    # Gabungkan semua bboxes dengan batch index
    targets_list = []
    for batch_idx, item in enumerate(batch):
        num_obj = item["num_objects"]
        if num_obj > 0:
            # Format: [batch_idx, class_id, x_center, y_center, w, h]
            target = torch.zeros((num_obj, 6), dtype=torch.float32)
            target[:, 0] = batch_idx
            target[:, 1] = item["class_ids"].float()
            target[:, 2:6] = item["bboxes"]
            targets_list.append(target)

    if targets_list:
        targets = torch.cat(targets_list, dim=0)
    else:
        targets = torch.zeros((0, 6), dtype=torch.float32)

    return {
        "images": images,
        "targets": targets,
        "image_paths": [item["image_path"] for item in batch],
        "original_shapes": [item["original_shape"] for item in batch],
        "num_objects": [item["num_objects"] for item in batch],
    }


if __name__ == "__main__":
    import sys

    print("=== DentalDataset Info ===")
    print(f"Kelas: {CLASS_NAMES}")
    print(f"Jumlah kelas: {NUM_CLASSES}")
    print(f"Ekstensi didukung: {DentalDataset.IMAGE_EXTENSIONS}")
    print("\nGunakan DentalDataset(images_dir, labels_dir) untuk memuat dataset.")
    print("Contoh:")
    print('  dataset = DentalDataset("dataset/splits/train/images",')
    print('                          "dataset/splits/train/labels",')
    print('                          img_size=640, mode="train")')
