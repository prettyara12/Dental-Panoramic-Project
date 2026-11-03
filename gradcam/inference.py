# ============================================================
# gradcam/inference.py
# Pipeline inference lengkap: deteksi + Grad-CAM + visualisasi.
# Mendukung checkpoint Ultralytics YOLO (31 kelas) dan model custom.
# ============================================================

import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union, Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ultralytics import YOLO
from model.preprocessing import preprocess, scale_boxes_to_original, load_image
from gradcam.gradcam import GradCAM, UltralyticsGradCAM, create_gradcam
from gradcam.visualize import (
    overlay_heatmap,
    create_pure_heatmap,
    draw_detections,
    create_gradcam_visualization,
    create_comparison_grid,
    save_visualization,
    get_class_name,
    draw_ground_truth,
)
from configs.config import (
    IMG_SIZE,
    CONFIDENCE_THRESHOLD, NMS_THRESHOLD,
    GRADCAM_ALPHA, GRADCAM_COLORMAP,
)


def parse_yolo_labels(
    label_input: Union[str, Path, None],
    image_shape: Tuple[int, int],
) -> List[Dict[str, Any]]:
    """
    Parse berkas atau teks anotasi format YOLO:
    <class_id> <x_center> <y_center> <width> <height>
    Semua koordinat normalisasi (0.0 - 1.0) dikonversi ke koordinat piksel citra asli.

    Args:
        label_input: Path file .txt atau string isi file label.
        image_shape: (height, width) citra asli dalam piksel.

    Returns:
        List[Dict[str, Any]]: Daftar bounding box ground truth:
            [{'class_id': int, 'bbox': [x1, y1, x2, y2]}, ...]
    """
    if not label_input:
        return []

    content = ""
    if isinstance(label_input, (str, Path)) and Path(str(label_input)).is_file():
        try:
            content = Path(str(label_input)).read_text(encoding="utf-8")
        except Exception:
            return []
    elif isinstance(label_input, str):
        content = label_input
    else:
        return []

    h, w = image_shape[:2]
    boxes = []

    for line in content.strip().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            coords = [float(p) for p in parts[1:]]

            # 1. Format Standard YOLO Bounding Box: cls_id cx cy bw bh
            if len(coords) == 4:
                cx, cy, bw, bh = coords
                abs_w = bw * w
                abs_h = bh * h
                x1 = max(0.0, (cx * w) - (abs_w / 2.0))
                y1 = max(0.0, (cy * h) - (abs_h / 2.0))
                x2 = min(float(w), (cx * w) + (abs_w / 2.0))
                y2 = min(float(h), (cy * h) + (abs_h / 2.0))

            # 2. Format YOLO Segmentation Polygon: cls_id x1 y1 x2 y2 ... xn yn
            elif len(coords) >= 6 and len(coords) % 2 == 0:
                xs = coords[0::2]
                ys = coords[1::2]
                x1 = max(0.0, min(xs) * w)
                y1 = max(0.0, min(ys) * h)
                x2 = min(float(w), max(xs) * w)
                y2 = min(float(h), max(ys) * h)
            else:
                continue

            if x2 > x1 and y2 > y1:
                boxes.append({
                    "class_id": cls_id,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                })
        except (ValueError, IndexError):
            continue

    return boxes



class DentalDetector:
    """
    Pipeline inference lengkap untuk deteksi penyakit gigi.

    Menggabungkan:
    1. Preprocessing citra
    2. Model inference (Ultralytics YOLO atau YOLOv8-ResNet custom)
    3. Postprocessing koordinat
    4. Grad-CAM explainability
    5. Visualisasi hasil

    Args:
        model: Objek Ultralytics YOLO atau model torch.nn.Module.
        device: Device (cuda/cpu). None = auto.
        conf_threshold: Confidence threshold untuk deteksi.
        nms_threshold: NMS IoU threshold.
        gradcam_layer: Layer target untuk Grad-CAM (jika custom).
        gradcam_method: "gradcam" atau "gradcam++".
    """

    def __init__(
        self,
        model: Any,
        device: Optional[torch.device] = None,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        nms_threshold: float = NMS_THRESHOLD,
        gradcam_layer: str = "backbone.layer4",
        gradcam_method: str = "gradcam",
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        # Cek apakah model adalah Ultralytics YOLO
        self.is_ultralytics = hasattr(model, "names") and hasattr(model, "predict")
        self.model = model

        self.gradcam: Union[GradCAM, UltralyticsGradCAM, Any]
        if self.is_ultralytics:
            # Ultralytics model
            self.class_names = model.names
            if hasattr(self.model, "to"):
                try:
                    self.model.to(self.device)
                except Exception:
                    pass
            # Setup Ultralytics Grad-CAM (otomatis mendeteksi modul Neck/SPPF)
            self.gradcam = UltralyticsGradCAM(model=self.model)
        else:
            # Custom PyTorch model
            self.model = model.to(device)
            self.model.eval()
            self.class_names = getattr(model, "class_names", {})
            self.gradcam = create_gradcam(
                model=self.model,
                target_layer_name=gradcam_layer,
                method=gradcam_method,
            )

    def detect(
        self,
        image_path: Union[str, Path],
        img_size: int = IMG_SIZE,
    ) -> Dict[str, Any]:
        """
        Jalankan deteksi pada satu citra.

        Args:
            image_path: Path ke file citra.
            img_size: Ukuran input model.

        Returns:
            Dictionary berisi:
            - "detections": Array (N, 6) [x1, y1, x2, y2, score, cls]
                           dalam koordinat citra asli.
            - "image": Citra asli (H, W, 3) RGB uint8.
            - "meta": Metadata preprocessing.
            - "num_detections": Jumlah deteksi.
            - "classes_found": List nama kelas yang terdeteksi.
        """
        original_image = load_image(image_path)

        if self.is_ultralytics:
            # Inferensi via Ultralytics predict
            results = self.model.predict(
                source=str(image_path),
                conf=self.conf_threshold,
                iou=self.nms_threshold,
                imgsz=img_size,
                device=self.device,
                verbose=False,
            )[0]

            boxes = results.boxes
            if len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                conf = boxes.conf.cpu().numpy()
                cls = boxes.cls.cpu().numpy()
                detections = np.column_stack([xyxy, conf, cls])
            else:
                detections = np.zeros((0, 6), dtype=np.float32)

            meta = {"img_size": img_size, "orig_shape": original_image.shape[:2]}
        else:
            # Inferensi custom model
            tensor, meta = preprocess(image_path, img_size=img_size)
            tensor = tensor.to(self.device)

            with torch.no_grad():
                preds = self.model.predict(
                    tensor,
                    conf_threshold=self.conf_threshold,
                    nms_threshold=self.nms_threshold,
                )[0]
                detections = preds.cpu().numpy()

            if len(detections) > 0:
                boxes = detections[:, :4]
                scaled_boxes = scale_boxes_to_original(boxes, meta)
                detections[:, :4] = scaled_boxes

        # Ekstrak nama kelas yang terdeteksi
        classes_found = []
        if len(detections) > 0:
            unique_classes = np.unique(detections[:, 5].astype(int))
            classes_found = [
                get_class_name(self.class_names, int(c))
                for c in unique_classes
            ]

        return {
            "detections": detections,
            "image": original_image,
            "meta": meta,
            "num_detections": len(detections),
            "classes_found": classes_found,
        }

    def detect_with_gradcam(
        self,
        image_path: Union[str, Path],
        img_size: int = IMG_SIZE,
        target_class: Optional[int] = None,
        all_classes: bool = True,
        ground_truth_boxes: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Jalankan deteksi + Grad-CAM pada satu citra.

        Args:
            image_path: Path ke file citra.
            img_size: Ukuran input model.
            target_class: Kelas target Grad-CAM. None = auto (skor tertinggi).
            all_classes: Generate heatmap perbandingan kelas.

        Returns:
            Dictionary hasil deteksi dan visualisasi Grad-CAM.
        """
        # 1. Jalankan deteksi
        result = self.detect(image_path, img_size=img_size)

        # 2. Siapkan tensor input untuk Grad-CAM (perlu gradien)
        tensor, meta = preprocess(image_path, img_size=img_size)
        tensor = tensor.to(self.device)

        # 3. Tentukan target class awal (default 'all' untuk mencakup seluruh penyakit yang terdeteksi)
        main_target_class = target_class if target_class is not None else "all"
        if len(result["detections"]) > 0:
            unique_classes = sorted(list(np.unique(result["detections"][:, 5].astype(int))))
        else:
            unique_classes = []

        # 4. Generate SEMUA Grad-CAM heatmaps (utama + seluruh kelas terdeteksi)
        # hanya dengan SATU forward pass menggunakan generate_batch_classes (6x-8x lebih cepat)
        batch_targets = [main_target_class] + [c for c in unique_classes if c != main_target_class]
        if hasattr(self.gradcam, "generate_batch_classes"):
            batch_heatmaps = self.gradcam.generate_batch_classes(
                tensor,
                target_classes=batch_targets,
                conf_threshold=self.conf_threshold,
            )
        else:
            batch_heatmaps = {
                t: self.gradcam.generate(tensor, target_class=t, conf_threshold=self.conf_threshold)
                for t in batch_targets
            }

        # Resize heatmap utama ke ukuran citra asli
        orig_h, orig_w = result["image"].shape[:2]
        heatmap = batch_heatmaps.get(main_target_class, list(batch_heatmaps.values())[0])
        heatmap_resized = cv2.resize(
            heatmap, (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )

        result["heatmap"] = heatmap_resized
        result["target_class"] = main_target_class

        # 5. Visualisasi overlay heatmap murni (tanpa bounding box), heatmap murni, dan visualisasi gabungan
        result["overlay"] = overlay_heatmap(
            image=result["image"],
            heatmap=heatmap_resized,
            alpha=GRADCAM_ALPHA,
            colormap=GRADCAM_COLORMAP,
        )

        result["pure_heatmap"] = create_pure_heatmap(
            heatmap=heatmap_resized,
            colormap=GRADCAM_COLORMAP,
        )

        result["visualization"] = create_gradcam_visualization(
            image=result["image"],
            heatmap=heatmap_resized,
            detections=result["detections"],
            target_class=None if main_target_class == "all" else main_target_class,
            class_names=self.class_names,
        )

        # 6. Generate heatmap dan bounding box per-penyakit (untuk filter dropdown & matriks komparasi)
        class_views = {}
        detected_classes_info = []

        for cls in unique_classes:
            cls_name = get_class_name(self.class_names, cls)
            cls_mask = result["detections"][:, 5].astype(int) == cls
            cls_dets = result["detections"][cls_mask]
            cls_count = int(len(cls_dets))

            detected_classes_info.append({
                "id": int(cls),
                "name": str(cls_name),
                "count": cls_count,
            })

            # Ambil heatmap kelas dari hasil batch single forward pass (tanpa re-run model)
            hm_cls = batch_heatmaps.get(cls, heatmap)
            hm_cls_resized = cv2.resize(hm_cls, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            overlay_cls = overlay_heatmap(
                image=result["image"],
                heatmap=hm_cls_resized,
                alpha=GRADCAM_ALPHA,
                colormap=GRADCAM_COLORMAP,
            )
            pure_hm_cls = create_pure_heatmap(
                heatmap=hm_cls_resized,
                colormap=GRADCAM_COLORMAP,
            )
            # Bounding box hanya untuk kelas ini
            det_img_cls = draw_detections(
                result["image"],
                cls_dets,
                class_names=self.class_names,
            )

            class_views[cls] = {
                "class_id": int(cls),
                "class_name": str(cls_name),
                "count": cls_count,
                "heatmap": hm_cls_resized,
                "overlay": overlay_cls,
                "pure_heatmap": pure_hm_cls,
                "detection_image": det_img_cls,
            }

        result["class_views"] = class_views
        result["detected_classes_info"] = detected_classes_info
        result["ground_truth_boxes"] = ground_truth_boxes if ground_truth_boxes is not None else []

        # Buat pasangan komparasi 2/3-panel per penyakit [Original | (Ground Truth) | Deteksi & Grad-CAM: <Penyakit>]
        comparison_pairs = []
        for idx, cls in enumerate(unique_classes):
            cview = class_views[cls]
            cls_mask = result["detections"][:, 5].astype(int) == cls
            cls_dets = result["detections"][cls_mask]
            pair_grid = create_comparison_grid(
                image=result["image"],
                heatmaps={cls: cview["heatmap"]},
                detections=cls_dets,
                class_names=self.class_names,
                ground_truth_boxes=ground_truth_boxes,
            )
            comparison_pairs.append({
                "index": idx,
                "class_id": cls,
                "class_name": cview["class_name"],
                "image": pair_grid,
            })
        result["comparison_pairs"] = comparison_pairs

        if len(unique_classes) == 0:
            result["comparison_grid"] = create_comparison_grid(
                image=result["image"],
                heatmaps={},
                detections=result["detections"],
                class_names=self.class_names,
                ground_truth_boxes=ground_truth_boxes,
            )
        elif len(comparison_pairs) > 0:
            result["comparison_grid"] = comparison_pairs[0]["image"]

        return result

    def save_results(
        self,
        result: Dict[str, Any],
        output_dir: Union[str, Path],
        prefix: str = "result",
    ) -> Dict[str, str]:
        """
        Simpan semua hasil visualisasi ke file di disk.

        Args:
            result: Output dari detect_with_gradcam().
            output_dir: Direktori tujuan.
            prefix: Prefix nama file (misal: "result").

        Returns:
            Dictionary {key: path_file}.
        """
        import json
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved = {}

        # 1. Simpan Grad-CAM Overlay murni (tanpa bounding box)
        overlay_img = result.get("overlay")
        if overlay_img is None and "heatmap" in result:
            overlay_img = overlay_heatmap(result["image"], result["heatmap"])
        elif overlay_img is None:
            overlay_img = result.get("visualization", result["image"])

        path_overlay = save_visualization(
            overlay_img,
            output_dir / f"{prefix}_gradcam_overlay.jpg",
        )
        saved["gradcam_overlay"] = path_overlay

        # Simpan juga sebagai result_gradcam.jpg untuk backward compatibility
        path_gradcam = save_visualization(
            overlay_img,
            output_dir / f"{prefix}_gradcam.jpg",
        )
        saved["visualization"] = path_gradcam

        # 2. Simpan Grad-CAM Heatmap murni
        pure_hm_img = result.get("pure_heatmap")
        if pure_hm_img is None and "heatmap" in result:
            pure_hm_img = create_pure_heatmap(result["heatmap"])

        if pure_hm_img is not None:
            path_hm = save_visualization(
                pure_hm_img,
                output_dir / f"{prefix}_gradcam_heatmap.jpg",
            )
            saved["gradcam_heatmap"] = path_hm

        # Refresh comparison grids jika ground_truth_boxes disertakan pada result
        gt_boxes = result.get("ground_truth_boxes")
        if gt_boxes and "class_views" in result:
            comparison_pairs = []
            for idx, (cls, cview) in enumerate(result["class_views"].items()):
                cls_mask = result["detections"][:, 5].astype(int) == cls
                cls_dets = result["detections"][cls_mask]
                pair_grid = create_comparison_grid(
                    image=result["image"],
                    heatmaps={cls: cview["heatmap"]},
                    detections=cls_dets,
                    class_names=self.class_names,
                    ground_truth_boxes=gt_boxes,
                )
                comparison_pairs.append({
                    "index": idx,
                    "class_id": cls,
                    "class_name": cview["class_name"],
                    "image": pair_grid,
                })
            result["comparison_pairs"] = comparison_pairs
            if len(comparison_pairs) > 0:
                result["comparison_grid"] = comparison_pairs[0]["image"]
        elif gt_boxes and len(result.get("detections", [])) == 0 and "image" in result:
            result["comparison_grid"] = create_comparison_grid(
                image=result["image"],
                heatmaps={},
                detections=result["detections"],
                class_names=self.class_names,
                ground_truth_boxes=gt_boxes,
            )

        # 3. Simpan grid perbandingan per penyakit dan fallback umum
        if "comparison_pairs" in result:
            for pair in result["comparison_pairs"]:
                idx = pair["index"]
                cls_name = pair["class_name"]
                clean_name = str(cls_name).lower().replace(" ", "_")

                # Simpan berdasar index numerik: result_comparison_0.jpg, result_comparison_1.jpg, ...
                p_idx = save_visualization(
                    pair["image"],
                    output_dir / f"{prefix}_comparison_{idx}.jpg",
                )
                saved[f"comparison_{idx}"] = p_idx

                # Simpan juga berdasar nama kelas: result_comparison_filling.jpg, ...
                save_visualization(
                    pair["image"],
                    output_dir / f"{prefix}_comparison_{clean_name}.jpg",
                )

        if "comparison_grid" in result:
            path = save_visualization(
                result["comparison_grid"],
                output_dir / f"{prefix}_comparison.jpg",
            )
            saved["comparison_grid"] = path
        elif "comparison_pairs" in result and len(result["comparison_pairs"]) > 0:
            path = save_visualization(
                result["comparison_pairs"][0]["image"],
                output_dir / f"{prefix}_comparison.jpg",
            )
            saved["comparison_grid"] = path

        # 4. Simpan citra anotasi deteksi (semua bounding box)
        if len(result["detections"]) > 0:
            det_img = draw_detections(
                result["image"],
                result["detections"],
                class_names=self.class_names,
            )
        else:
            det_img = result["image"]

        # Simpan kedua format nama (plural dan singular) untuk kompatibilitas penuh
        path = save_visualization(
            det_img,
            output_dir / f"{prefix}_detections.jpg",
        )
        save_visualization(
            det_img,
            output_dir / f"{prefix}_detection.jpg",
        )
        saved["detections"] = path

        # 5. Simpan citra per-kelas untuk dropdown filter
        if "class_views" in result:
            for cls_id, cview in result["class_views"].items():
                save_visualization(
                    cview["detection_image"],
                    output_dir / f"{prefix}_detections_class_{cls_id}.jpg",
                )
                save_visualization(
                    cview["overlay"],
                    output_dir / f"{prefix}_gradcam_overlay_class_{cls_id}.jpg",
                )
                save_visualization(
                    cview["pure_heatmap"],
                    output_dir / f"{prefix}_gradcam_heatmap_class_{cls_id}.jpg",
                )

        # 6. Simpan info metadata kelas terdeteksi (info.json)
        gt_boxes = result.get("ground_truth_boxes") or []
        gt_classes_info = []
        if gt_boxes:
            from collections import Counter
            gt_counts = Counter(int(b["class_id"]) for b in gt_boxes)
            for cls_id in sorted(gt_counts.keys()):
                cname = get_class_name(self.class_names, cls_id)
                gt_classes_info.append({
                    "id": cls_id,
                    "name": str(cname),
                    "count": gt_counts[cls_id],
                })

        dets = result.get("detections")
        num_dets = int(len(dets)) if dets is not None else 0

        info_data = {
            "original_image": result.get("original_image", ""),
            "num_detections": num_dets,
            "detected_classes": result.get("detected_classes_info", []),
            "has_ground_truth": bool(gt_boxes),
            "ground_truth_count": len(gt_boxes),
            "ground_truth_classes": gt_classes_info,
        }
        with open(output_dir / "info.json", "w", encoding="utf-8") as f:
            json.dump(info_data, f, indent=2, ensure_ascii=False)

        # 7. Simpan citra visualisasi Ground Truth jika tersedia
        if gt_boxes:
            gt_all_img = draw_ground_truth(
                result["image"],
                gt_boxes,
                class_names=self.class_names,
            )
            path_gt = save_visualization(
                gt_all_img,
                output_dir / f"{prefix}_ground_truth.jpg",
            )
            saved["ground_truth"] = path_gt

            # Simpan Ground Truth per-kelas untuk dropdown filter
            unique_gt_classes = set(int(b["class_id"]) for b in gt_boxes)
            for cls_id in unique_gt_classes:
                gt_cls_img = draw_ground_truth(
                    result["image"],
                    gt_boxes,
                    class_names=self.class_names,
                    target_class=cls_id,
                )
                save_visualization(
                    gt_cls_img,
                    output_dir / f"{prefix}_ground_truth_class_{cls_id}.jpg",
                )

        return saved


    def cleanup(self):
        """Bersihkan resources Grad-CAM."""
        if hasattr(self, "gradcam") and hasattr(self.gradcam, "remove_hooks"):
            self.gradcam.remove_hooks()


def load_detector(
    checkpoint_path: Union[str, Path],
    backbone_name: str = "resnet50",
    device: Optional[torch.device] = None,
    **kwargs,
) -> DentalDetector:
    """
    Load model dari checkpoint dan buat instance DentalDetector.
    Mendukung checkpoint Ultralytics (.pt) dan checkpoint PyTorch custom.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(checkpoint_path)

    # Coba muat dengan Ultralytics YOLO terlebih dahulu
    try:
        model = YOLO(str(checkpoint_path))
        return DentalDetector(model=model, device=device, **kwargs)
    except Exception as e:
        # Fallback ke model custom jika format lama
        from model.yolov8_resnet import build_model
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = checkpoint.get("config", {})
        model = build_model(
            backbone_name=config.get("backbone", backbone_name),
            num_classes=config.get("num_classes", 3),
            img_size=config.get("img_size", IMG_SIZE),
            pretrained=False,
            reg_max=config.get("reg_max", 16),
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        return DentalDetector(model=model, device=device, **kwargs)


if __name__ == "__main__":
    print("=== Test DentalDetector Ultralytics ===\n")
    ckpt = Path("model/checkpoints/best_resnet50.pt")
    if ckpt.exists():
        detector = load_detector(ckpt)
        print(f"Model Ultralytics berhasil di-load! Jumlah kelas: {len(detector.class_names)}")
        detector.cleanup()
    else:
        print("Checkpoint belum tersedia untuk pengujian lokal.")
