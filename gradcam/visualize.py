# ============================================================
# gradcam/visualize.py
# Visualisasi Grad-CAM: overlay heatmap pada citra asli,
# bounding box, dan annotasi kelas.
# ============================================================

import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Union, Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import (
    CLASS_NAMES, GRADCAM_COLORMAP, GRADCAM_ALPHA,
)


# Mapping colormap string → OpenCV constant
COLORMAP_OPTIONS = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "inferno": cv2.COLORMAP_INFERNO,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
    "plasma": cv2.COLORMAP_PLASMA,
}

# Warna per kelas untuk bounding box (BGR format OpenCV)
CLASS_COLORS = {
    0: (0, 0, 255),     # Caries — Merah
    1: (0, 165, 255),   # Crown — Oranye
    2: (0, 255, 255),   # Filling — Kuning
}


def get_class_color(cls_id: int) -> Tuple[int, int, int]:
    """Menghasilkan warna konsisten per class_id (BGR format OpenCV)."""
    if cls_id in CLASS_COLORS:
        return CLASS_COLORS[cls_id]
    hue = int((cls_id * 137.5) % 180)
    hsv = np.uint8([[[hue, 220, 240]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


def get_class_name(class_names: Any, cls_id: int) -> str:
    """Mengambil nama label kelas secara aman dari dict (model.names) atau list."""
    if class_names is None:
        return f"class_{cls_id}"
    if isinstance(class_names, dict):
        return str(class_names.get(cls_id, class_names.get(str(cls_id), f"class_{cls_id}")))
    if isinstance(class_names, (list, tuple)):
        return class_names[cls_id] if cls_id < len(class_names) else f"class_{cls_id}"
    return f"class_{cls_id}"


def apply_colormap(
    heatmap: np.ndarray,
    colormap: str = GRADCAM_COLORMAP,
) -> np.ndarray:
    """
    Terapkan colormap pada heatmap Grad-CAM.

    Args:
        heatmap: Grad-CAM heatmap (H, W), float32, range [0, 1].
        colormap: Nama colormap ("jet", "hot", "inferno", dll).

    Returns:
        Citra berwarna (H, W, 3), dtype uint8, BGR format.
    """
    # Konversi ke uint8 (0-255)
    heatmap_uint8 = (heatmap * 255).astype(np.uint8)

    # Apply colormap
    cv2_cmap = COLORMAP_OPTIONS.get(colormap, cv2.COLORMAP_JET)
    colored = cv2.applyColorMap(heatmap_uint8, cv2_cmap)

    return colored


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = GRADCAM_ALPHA,
    colormap: str = GRADCAM_COLORMAP,
) -> np.ndarray:
    """
    Overlay heatmap Grad-CAM pada citra asli.

    Args:
        image: Citra asli (H, W, 3), RGB, uint8.
        heatmap: Grad-CAM heatmap (H', W'), float32, [0, 1].
        alpha: Transparansi overlay (0 = hanya citra, 1 = hanya heatmap).
        colormap: Nama colormap.

    Returns:
        Citra overlay (H, W, 3), RGB, uint8.
    """
    h, w = image.shape[:2]

    # Resize heatmap ke ukuran citra jika berbeda
    if heatmap.shape[0] != h or heatmap.shape[1] != w:
        heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)

    # Apply colormap (menghasilkan BGR)
    colored_heatmap = apply_colormap(heatmap, colormap)

    # Konversi citra ke BGR untuk blending
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Blend: overlay = (1-alpha) * image + alpha * heatmap
    overlay = cv2.addWeighted(image_bgr, 1 - alpha, colored_heatmap, alpha, 0)

    # Konversi kembali ke RGB
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    return overlay_rgb


def create_pure_heatmap(
    heatmap: np.ndarray,
    colormap: str = GRADCAM_COLORMAP,
) -> np.ndarray:
    """
    Buat citra heatmap Grad-CAM murni (tanpa superposisi citra panoramik).

    Args:
        heatmap: Grad-CAM heatmap (H, W), float32, range [0, 1].
        colormap: Nama colormap ("jet", "hot", dll).

    Returns:
        Citra RGB (H, W, 3), uint8.
    """
    colored_bgr = apply_colormap(heatmap, colormap)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def draw_detections(
    image: np.ndarray,
    detections: np.ndarray,
    class_names: Any = None,
    line_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    Gambar bounding box dan label deteksi pada citra.

    Args:
        image: Citra (H, W, 3), RGB, uint8.
        detections: Array (N, 6) — [x1, y1, x2, y2, score, class_id].
        class_names: Mapping nama kelas (dict dari model.names atau list).
        line_thickness: Ketebalan garis bbox.
        font_scale: Ukuran font label.

    Returns:
        Citra dengan bounding box (H, W, 3), RGB, uint8.
    """
    img = image.copy()
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for det in detections:
        x1, y1, x2, y2, score, cls_id = det
        cls_id = int(cls_id)
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Warna kelas dinamis
        color = get_class_color(cls_id)

        # Gambar bbox
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, line_thickness)

        # Label kelas dinamis
        cls_name = get_class_name(class_names, cls_id)
        label = f"{cls_name} {score:.2f}"

        # Background label
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(
            img_bgr,
            (x1, y1 - th - 8),
            (x1 + tw + 4, y1),
            color, -1
        )
        cv2.putText(
            img_bgr, label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),  # Putih
            1,
            cv2.LINE_AA,
        )

    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def create_gradcam_visualization(
    image: np.ndarray,
    heatmap: np.ndarray,
    detections: Optional[np.ndarray] = None,
    target_class: Optional[int] = None,
    alpha: float = GRADCAM_ALPHA,
    colormap: str = GRADCAM_COLORMAP,
    class_names: Any = None,
    label_prefix: str = "Deteksi & Grad-CAM",
) -> np.ndarray:
    """
    Buat visualisasi Grad-CAM lengkap: overlay + deteksi.

    Menggabungkan:
    1. Overlay heatmap pada citra
    2. Bounding box deteksi (jika ada)
    3. Label kelas target

    Args:
        image: Citra asli (H, W, 3), RGB, uint8.
        heatmap: Grad-CAM heatmap (H', W'), float32, [0, 1].
        detections: Deteksi (N, 6) — [x1, y1, x2, y2, score, class_id].
        target_class: Kelas target Grad-CAM (untuk label).
        alpha: Transparansi overlay.
        colormap: Nama colormap.
        class_names: Mapping nama kelas (dict atau list).
        label_prefix: Prefix teks label visualisasi.

    Returns:
        Citra visualisasi (H, W, 3), RGB, uint8.
    """
    # Step 1: Overlay heatmap
    vis = overlay_heatmap(image, heatmap, alpha=alpha, colormap=colormap)

    # Step 2: Gambar deteksi (jika ada)
    if detections is not None and len(detections) > 0:
        vis = draw_detections(vis, detections, class_names=class_names)

    # Step 3: Label kelas target (pojok kiri atas)
    if target_class is not None:
        cls_name = get_class_name(class_names, target_class)
        cls_name_display = cls_name.title() if isinstance(cls_name, str) else str(cls_name)
        label = f"{label_prefix}: {cls_name_display}"
    elif label_prefix:
        label = label_prefix
    else:
        label = None

    if label:
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        font_scale = 0.8
        thickness = 2
        # Pastikan ukuran teks muat dalam lebar citra
        while font_scale > 0.4:
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0]
            if text_size[0] <= vis_bgr.shape[1] - 20:
                break
            font_scale -= 0.05

        cv2.putText(
            vis_bgr, label,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        vis = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)

    return vis


def create_comparison_grid(
    image: np.ndarray,
    heatmaps: Dict[int, np.ndarray],
    detections: Optional[np.ndarray] = None,
    ground_truth_boxes: Optional[List[Dict[str, Any]]] = None,
    alpha: float = GRADCAM_ALPHA,
    colormap: str = GRADCAM_COLORMAP,
    class_names: Any = None,
) -> np.ndarray:
    """
    Buat grid perbandingan Grad-CAM untuk semua kelas.

    Layout:
    - Dengan Ground Truth (3-Panel): [Original | Ground Truth: <Kelas> | Deteksi & Grad-CAM: <Kelas>]
    - Tanpa Ground Truth (2-Panel): [Original | Deteksi & Grad-CAM: <Kelas>]

    Args:
        image: Citra asli (H, W, 3), RGB, uint8.
        heatmaps: Dictionary {class_id: heatmap}.
        detections: Deteksi (opsional).
        ground_truth_boxes: List anotasi ground truth [{'class_id': int, 'bbox': [x1, y1, x2, y2]}].
        alpha: Transparansi overlay.
        colormap: Nama colormap.
        class_names: Nama kelas.

    Returns:
        Grid citra (H, W * num_panels, 3), RGB, uint8.
    """
    panels = []

    # Panel 1 (Paling Kiri): Citra rontgen panoramik asli MURNI tanpa bounding box
    original = image.copy()
    orig_bgr = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    cv2.putText(orig_bgr, "Original", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    panels.append(cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB))

    # Panel 2 (Tengah): Ground Truth Anotasi jika tersedia
    if ground_truth_boxes is not None and len(ground_truth_boxes) > 0:
        # Jika heatmaps punya 1 kelas (per-penyakit), filter ground truth untuk kelas tersebut
        gt_target_cls = list(heatmaps.keys())[0] if len(heatmaps) == 1 else None
        gt_panel = draw_ground_truth(
            image,
            ground_truth_boxes,
            class_names=class_names,
            target_class=gt_target_cls,
            include_banner=False,
            label_prefix="Ground Truth",
        )
        panels.append(gt_panel)

    # Panel 3 (Paling Kanan): Deteksi & Grad-CAM per kelas
    if len(heatmaps) > 0:
        for cls_id in sorted(heatmaps.keys()):
            hm = heatmaps[cls_id]

            # Saring deteksi khusus hanya untuk kelas ini agar bounding box sesuai dengan kelas panel
            cls_detections = None
            if detections is not None and len(detections) > 0:
                cls_mask = detections[:, 5].astype(int) == cls_id
                cls_detections = detections[cls_mask]

            vis = create_gradcam_visualization(
                image, hm,
                detections=cls_detections,
                target_class=cls_id,
                alpha=alpha,
                colormap=colormap,
                class_names=class_names,
                label_prefix="Deteksi & Grad-CAM",
            )
            panels.append(vis)
    else:
        # Fallback jika tidak ada deteksi patologi (normal)
        norm_img = image.copy()
        norm_bgr = cv2.cvtColor(norm_img, cv2.COLOR_RGB2BGR)
        cv2.putText(norm_bgr, "Hasil Deteksi: Normal", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB))

    # Resize semua ke ukuran yang sama
    target_h = panels[0].shape[0]
    target_w = panels[0].shape[1]
    resized = []
    for p in panels:
        if p.shape[0] != target_h or p.shape[1] != target_w:
            p = cv2.resize(p, (target_w, target_h))
        resized.append(p)

    # Horizontal concat
    grid = np.concatenate(resized, axis=1)

    return grid


def save_visualization(
    image: np.ndarray,
    output_path: Union[str, Path],
    quality: int = 95,
) -> str:
    """
    Simpan citra visualisasi ke file.

    Args:
        image: Citra (H, W, 3), RGB, uint8.
        output_path: Path file output (.jpg/.png).
        quality: Kualitas JPEG (0-100).

    Returns:
        String path file yang disimpan.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Konversi RGB → BGR untuk OpenCV
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if output_path.suffix.lower() in [".jpg", ".jpeg"]:
        cv2.imwrite(str(output_path), image_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        cv2.imwrite(str(output_path), image_bgr)

    return str(output_path)


def draw_ground_truth(
    image: np.ndarray,
    ground_truth_boxes: List[Dict[str, Any]],
    class_names: Any = None,
    target_class: Optional[int] = None,
    line_thickness: int = 2,
    font_scale: float = 0.55,
    include_banner: bool = True,
    label_prefix: str = "Ground Truth",
) -> np.ndarray:
    """
    Gambar Ground Truth anotasi pada citra rontgen.
    Menampilkan header 'Ground truth (N)' di bagian atas (jika include_banner=True) atau
    label teks di pojok kiri atas citra (jika include_banner=False).

    Args:
        image: Citra (H, W, 3), RGB, uint8.
        ground_truth_boxes: List dict [{'class_id': int, 'bbox': [x1, y1, x2, y2]}].
        class_names: Mapping nama kelas (dict atau list).
        target_class: Jika diisi, hanya gambar kelas tersebut.
        line_thickness: Ketebalan garis bounding box.
        font_scale: Ukuran font teks label.
        include_banner: Tambahkan banner header putih di atas citra.
        label_prefix: Prefix teks label ketika include_banner=False.

    Returns:
        Citra RGB uint8 dengan Ground Truth overlay.
    """
    if target_class is not None:
        filtered_boxes = [b for b in ground_truth_boxes if b.get("class_id") == target_class]
        target_name = get_class_name(class_names, target_class)
        title = f"Ground truth - {target_name} ({len(filtered_boxes)})"
    else:
        filtered_boxes = list(ground_truth_boxes)
        title = f"Ground truth ({len(filtered_boxes)})"

    img = image.copy()
    h, w = img.shape[:2]
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    for item in filtered_boxes:
        cls_id = int(item["class_id"])
        x1, y1, x2, y2 = [int(v) for v in item["bbox"]]
        color = get_class_color(cls_id)

        # Gambar bounding box
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, line_thickness)

        # Label tag nama kelas
        cls_name = get_class_name(class_names, cls_id)
        (tw, th), _ = cv2.getTextSize(cls_name, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)

        tag_y1 = max(0, y1 - th - 8)
        tag_y2 = y1 if y1 - th - 8 >= 0 else y1 + th + 8
        text_y = y1 - 4 if y1 - th - 8 >= 0 else y1 + th + 4

        cv2.rectangle(img_bgr, (x1, tag_y1), (x1 + tw + 6, tag_y2), color, -1)
        cv2.putText(
            img_bgr, cls_name,
            (x1 + 3, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if not include_banner:
        if target_class is not None:
            cls_name = get_class_name(class_names, target_class)
            cls_name_display = cls_name.title() if isinstance(cls_name, str) else str(cls_name)
            label = f"{label_prefix}: {cls_name_display}"
        elif label_prefix:
            label = label_prefix
        else:
            label = None

        if label:
            txt_scale = 0.8
            txt_thick = 2
            while txt_scale > 0.4:
                text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, txt_scale, txt_thick)[0]
                if text_size[0] <= img_bgr.shape[1] - 20:
                    break
                txt_scale -= 0.05
            cv2.putText(
                img_bgr, label,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                txt_scale,
                (255, 255, 255),
                txt_thick,
                cv2.LINE_AA,
            )
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Tambahkan banner header putih di atas seperti matplotlib title pada Gambar 1
    banner_height = 45
    banner = np.ones((banner_height, w, 3), dtype=np.uint8) * 255
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    title_x = max(10, (w - tw) // 2)
    title_y = (banner_height + th) // 2 - 2
    cv2.putText(
        banner, title,
        (title_x, title_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    combined_bgr = np.vstack([banner, img_bgr])
    return cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)



if __name__ == "__main__":
    print("=== Test Visualisasi Grad-CAM ===\n")

    # Dummy data
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    dummy_heatmap = np.random.rand(480, 640).astype(np.float32)
    dummy_detections = np.array([
        [100, 100, 300, 250, 0.95, 0],  # Dental Caries
        [350, 200, 500, 400, 0.87, 1],  # Periapical Lesion
    ])

    # Test overlay
    overlay = overlay_heatmap(dummy_image, dummy_heatmap)
    print(f"Overlay shape: {overlay.shape}, dtype: {overlay.dtype}")

    # Test full visualization
    vis = create_gradcam_visualization(
        dummy_image, dummy_heatmap,
        detections=dummy_detections,
        target_class=0,
    )
    print(f"Visualization shape: {vis.shape}")

    # Test grid
    heatmaps = {
        0: np.random.rand(480, 640).astype(np.float32),
        1: np.random.rand(480, 640).astype(np.float32),
        2: np.random.rand(480, 640).astype(np.float32),
    }
    grid = create_comparison_grid(dummy_image, heatmaps, dummy_detections)
    print(f"Grid shape: {grid.shape}")

    print("\nVisualisasi berhasil!")
