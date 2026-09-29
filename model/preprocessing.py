# ============================================================
# model/preprocessing.py
# Preprocessing pipeline sesuai spesifikasi BAB 3 skripsi:
#   1. Baca & decode citra (.jpg/.png) → array piksel
#   2. Konversi ke RGB 3-channel
#   3. Resize/letterbox ke 640x640 (aspect ratio dijaga, padding)
#   4. Normalisasi piksel 0-255 → 0.0-1.0
#   5. Transform ke tensor [batch, channel, height, width]
# ============================================================

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Tuple, Optional, Union


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """
    Langkah 1 & 2: Baca citra dari file dan konversi ke RGB.

    Args:
        image_path: Path ke file citra (.jpg/.png).

    Returns:
        Citra dalam format numpy array RGB (H, W, 3), dtype uint8.

    Raises:
        FileNotFoundError: Jika file tidak ditemukan.
        ValueError: Jika file tidak bisa di-decode sebagai citra.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"File citra tidak ditemukan: {image_path}")

    # Baca citra dengan OpenCV (menghasilkan BGR)
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal decode citra: {image_path}")

    # Konversi BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def letterbox(
    image: np.ndarray,
    target_size: int = 640,
    color: Tuple[int, int, int] = (114, 114, 114),
    auto: bool = False,
    scale_fill: bool = False,
    scale_up: bool = True,
    stride: int = 32,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Langkah 3: Resize citra dengan mempertahankan aspect ratio (letterbox).
    Menambahkan padding abu-abu agar dimensi menjadi target_size x target_size.

    Args:
        image: Citra input (H, W, 3), dtype uint8.
        target_size: Ukuran target (default 640).
        color: Warna padding RGB (default abu-abu 114,114,114).
        auto: Jika True, padding minimal (kelipatan stride).
        scale_fill: Jika True, stretch tanpa padding (abaikan aspect ratio).
        scale_up: Jika True, izinkan upscaling; False = hanya downscale.
        stride: Stride untuk alignment padding (default 32).

    Returns:
        Tuple berisi:
        - img_letterboxed: Citra hasil letterbox (target_size, target_size, 3).
        - ratio: Rasio scaling yang digunakan.
        - padding: (dw, dh) jumlah padding yang ditambahkan.
    """
    shape = image.shape[:2]  # (height, width) asli
    new_shape = (target_size, target_size)

    # Hitung rasio scaling
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scale_up:
        r = min(r, 1.0)  # Hanya downscale, jangan upscale

    # Hitung ukuran baru setelah scaling
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))  # (w, h)

    # Hitung padding yang diperlukan
    dw = new_shape[1] - new_unpad[0]  # padding width
    dh = new_shape[0] - new_unpad[1]  # padding height

    if auto:
        # Padding minimal (kelipatan stride)
        dw = dw % stride
        dh = dh % stride
    elif scale_fill:
        # Stretch ke target tanpa padding
        dw, dh = 0, 0
        new_unpad = (new_shape[1], new_shape[0])
        r = new_shape[1] / shape[1]  # rasio berdasarkan width

    # Bagi padding rata kiri-kanan / atas-bawah
    dw_half = dw / 2
    dh_half = dh / 2

    # Resize citra
    if shape[::-1] != new_unpad:
        image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

    # Tambahkan padding
    top = int(round(dh_half - 0.1))
    bottom = int(round(dh_half + 0.1))
    left = int(round(dw_half - 0.1))
    right = int(round(dw_half + 0.1))

    image = cv2.copyMakeBorder(
        image, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=color
    )

    return image, r, (dw_half, dh_half)


def normalize(image: np.ndarray) -> np.ndarray:
    """
    Langkah 4: Normalisasi piksel dari range 0-255 ke range 0.0-1.0.

    Args:
        image: Citra input (H, W, 3), dtype uint8.

    Returns:
        Citra normalized (H, W, 3), dtype float32, range [0, 1].
    """
    return image.astype(np.float32) / 255.0


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """
    Langkah 5: Konversi numpy array ke PyTorch tensor.
    Ubah layout dari (H, W, C) ke (C, H, W).

    Args:
        image: Citra normalized (H, W, 3), dtype float32.

    Returns:
        Tensor (3, H, W), dtype float32.
    """
    # HWC → CHW
    image = np.ascontiguousarray(image.transpose(2, 0, 1))
    return torch.from_numpy(image).float()


def add_batch_dim(tensor: torch.Tensor) -> torch.Tensor:
    """
    Tambahkan dimensi batch: (C, H, W) → (1, C, H, W).

    Args:
        tensor: Tensor (C, H, W).

    Returns:
        Tensor (1, C, H, W).
    """
    return tensor.unsqueeze(0)


def preprocess(
    image_path: Union[str, Path],
    img_size: int = 640,
    letterbox_color: Tuple[int, int, int] = (114, 114, 114),
    add_batch: bool = True,
) -> Tuple[torch.Tensor, dict]:
    """
    Pipeline preprocessing lengkap: load → RGB → letterbox → normalize → tensor.

    Sesuai spesifikasi BAB 3:
    - Input: path ke file citra (.jpg/.png)
    - Output: tensor [1, 3, 640, 640] (jika add_batch=True)
              atau [3, 640, 640] (jika add_batch=False)

    Args:
        image_path: Path ke file citra.
        img_size: Ukuran target (default 640).
        letterbox_color: Warna padding (default abu-abu).
        add_batch: Apakah menambahkan dimensi batch.

    Returns:
        Tuple berisi:
        - tensor: Tensor citra yang sudah dipreprocess.
        - meta: Dictionary metadata (original shape, ratio, padding)
                untuk mengembalikan koordinat ke ukuran asli.
    """
    # 1-2. Baca & decode citra, konversi ke RGB
    img = load_image(image_path)
    original_shape = img.shape[:2]  # (H, W)

    # 3. Letterbox ke img_size x img_size
    img_lb, ratio, pad = letterbox(img, target_size=img_size, color=letterbox_color)

    # 4. Normalisasi 0-255 → 0-1
    img_norm = normalize(img_lb)

    # 5. Transform ke tensor (C, H, W)
    tensor = to_tensor(img_norm)

    # Tambahkan dimensi batch jika diminta
    if add_batch:
        tensor = add_batch_dim(tensor)

    # Metadata untuk inverse-transform koordinat prediksi
    meta = {
        "original_shape": original_shape,
        "ratio": ratio,
        "padding": pad,
        "img_size": img_size,
    }

    return tensor, meta


def scale_boxes_to_original(
    boxes: np.ndarray,
    meta: dict,
) -> np.ndarray:
    """
    Inverse-transform: konversi bounding box dari koordinat letterbox
    kembali ke koordinat citra asli.

    Args:
        boxes: Bounding box format (x1, y1, x2, y2) pada citra letterbox.
               Shape (N, 4).
        meta: Metadata dari fungsi preprocess().

    Returns:
        Bounding box pada koordinat citra asli, shape (N, 4).
    """
    if len(boxes) == 0:
        return boxes

    boxes = boxes.copy().astype(np.float32)
    pad_w, pad_h = meta["padding"]
    ratio = meta["ratio"]

    # Hapus padding
    boxes[:, [0, 2]] -= pad_w
    boxes[:, [1, 3]] -= pad_h

    # Reverse scaling
    boxes[:, :4] /= ratio

    # Clip ke batas citra asli
    orig_h, orig_w = meta["original_shape"]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

    return boxes


def yolo_to_xyxy(
    boxes: np.ndarray,
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """
    Konversi bounding box dari format YOLO (normalized) ke format xyxy (pixel).

    Format YOLO: (x_center, y_center, width, height) normalized [0, 1]
    Format xyxy: (x1, y1, x2, y2) dalam piksel

    Args:
        boxes: Bounding box YOLO format, shape (N, 4).
        img_width: Lebar citra dalam piksel.
        img_height: Tinggi citra dalam piksel.

    Returns:
        Bounding box xyxy format, shape (N, 4).
    """
    if len(boxes) == 0:
        return boxes

    boxes = boxes.copy().astype(np.float32)

    # De-normalize
    x_center = boxes[:, 0] * img_width
    y_center = boxes[:, 1] * img_height
    w = boxes[:, 2] * img_width
    h = boxes[:, 3] * img_height

    # Center → corner
    x1 = x_center - w / 2
    y1 = y_center - h / 2
    x2 = x_center + w / 2
    y2 = y_center + h / 2

    return np.stack([x1, y1, x2, y2], axis=1)


def xyxy_to_yolo(
    boxes: np.ndarray,
    img_width: int,
    img_height: int,
) -> np.ndarray:
    """
    Konversi bounding box dari format xyxy (pixel) ke format YOLO (normalized).

    Args:
        boxes: Bounding box xyxy format, shape (N, 4).
        img_width: Lebar citra dalam piksel.
        img_height: Tinggi citra dalam piksel.

    Returns:
        Bounding box YOLO format, shape (N, 4), normalized [0, 1].
    """
    if len(boxes) == 0:
        return boxes

    boxes = boxes.copy().astype(np.float32)

    x_center = (boxes[:, 0] + boxes[:, 2]) / 2.0 / img_width
    y_center = (boxes[:, 1] + boxes[:, 3]) / 2.0 / img_height
    w = (boxes[:, 2] - boxes[:, 0]) / img_width
    h = (boxes[:, 3] - boxes[:, 1]) / img_height

    return np.stack([x_center, y_center, w, h], axis=1)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <path_to_image>")
        print("Contoh: python preprocessing.py dataset/raw/images/sample.jpg")
        sys.exit(1)

    img_path = sys.argv[1]
    print(f"Preprocessing: {img_path}")

    tensor, meta = preprocess(img_path, img_size=640)
    print(f"  Original shape : {meta['original_shape']}")
    print(f"  Output tensor  : {tensor.shape}")
    print(f"  Dtype          : {tensor.dtype}")
    print(f"  Value range    : [{tensor.min():.4f}, {tensor.max():.4f}]")
    print(f"  Ratio          : {meta['ratio']:.4f}")
    print(f"  Padding        : {meta['padding']}")
