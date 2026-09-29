# ============================================================
# gradcam/inference.py
# Pipeline inference lengkap: deteksi + Grad-CAM + visualisasi.
# Digunakan oleh Flask web app dan CLI.
# ============================================================

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Union

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.preprocessing import preprocess, scale_boxes_to_original
from model.yolov8_resnet import YOLOv8ResNet
from gradcam.gradcam import GradCAM, create_gradcam
from gradcam.visualize import (
    overlay_heatmap,
    draw_detections,
    create_gradcam_visualization,
    create_comparison_grid,
    save_visualization,
)
from configs.config import (
    CLASS_NAMES, NUM_CLASSES, IMG_SIZE,
    CONFIDENCE_THRESHOLD, NMS_THRESHOLD,
    GRADCAM_ALPHA, GRADCAM_COLORMAP,
)


class DentalDetector:
    """
    Pipeline inference lengkap untuk deteksi penyakit gigi.

    Menggabungkan:
    1. Preprocessing citra (letterbox, normalize)
    2. Model inference (YOLOv8-ResNet)
    3. Postprocessing (NMS, coordinate scaling)
    4. Grad-CAM explainability
    5. Visualisasi hasil

    Args:
        model: YOLOv8ResNet model yang sudah di-load.
        device: Device (cuda/cpu).
        conf_threshold: Confidence threshold untuk deteksi.
        nms_threshold: NMS IoU threshold.
        gradcam_layer: Layer target untuk Grad-CAM.
        gradcam_method: "gradcam" atau "gradcam++".
    """

    def __init__(
        self,
        model: YOLOv8ResNet,
        device: torch.device = None,
        conf_threshold: float = CONFIDENCE_THRESHOLD,
        nms_threshold: float = NMS_THRESHOLD,
        gradcam_layer: str = "backbone.layer4",
        gradcam_method: str = "gradcam",
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        # Setup Grad-CAM
        self.gradcam = create_gradcam(
            model=self.model,
            target_layer_name=gradcam_layer,
            method=gradcam_method,
        )

    @torch.no_grad()
    def detect(
        self,
        image_path: Union[str, Path],
        img_size: int = IMG_SIZE,
    ) -> Dict:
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
        from model.preprocessing import load_image

        # Load citra asli
        original_image = load_image(image_path)

        # Preprocess
        tensor, meta = preprocess(image_path, img_size=img_size)
        tensor = tensor.to(self.device)

        # Inference
        detections = self.model.predict(
            tensor,
            conf_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )[0]  # Batch size = 1

        detections = detections.cpu().numpy()

        # Scale boxes ke koordinat citra asli
        if len(detections) > 0:
            # Deteksi dalam koordinat img_size, perlu scale ke asli
            boxes = detections[:, :4]
            scaled_boxes = scale_boxes_to_original(boxes, meta)
            detections[:, :4] = scaled_boxes

        # Kelas yang terdeteksi
        classes_found = []
        if len(detections) > 0:
            unique_classes = np.unique(detections[:, 5].astype(int))
            classes_found = [
                CLASS_NAMES[c] if c < len(CLASS_NAMES) else f"class_{c}"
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
    ) -> Dict:
        """
        Jalankan deteksi + Grad-CAM pada satu citra.

        Args:
            image_path: Path ke file citra.
            img_size: Ukuran input model.
            target_class: Kelas target Grad-CAM. None = auto.
            all_classes: Generate heatmap untuk semua kelas.

        Returns:
            Dictionary berisi semua dari detect() ditambah:
            - "heatmap": Heatmap Grad-CAM (H, W) float32.
            - "heatmaps_all": Dict {cls_id: heatmap} (jika all_classes=True).
            - "visualization": Citra overlay (H, W, 3) RGB uint8.
            - "comparison_grid": Grid perbandingan semua kelas.
        """
        # Deteksi terlebih dahulu
        result = self.detect(image_path, img_size=img_size)

        # Preprocess untuk Grad-CAM (perlu gradient)
        tensor, meta = preprocess(image_path, img_size=img_size)
        tensor = tensor.to(self.device)

        # Tentukan target class
        if target_class is None and len(result["detections"]) > 0:
            # Kelas dengan score tertinggi
            best_idx = result["detections"][:, 4].argmax()
            target_class = int(result["detections"][best_idx, 5])
        elif target_class is None:
            target_class = 0  # Default

        # Generate Grad-CAM heatmap
        heatmap = self.gradcam.generate(
            tensor, target_class=target_class
        )

        # Resize heatmap ke ukuran citra asli
        import cv2
        orig_h, orig_w = result["image"].shape[:2]
        heatmap_resized = cv2.resize(
            heatmap, (orig_w, orig_h),
            interpolation=cv2.INTER_LINEAR,
        )

        result["heatmap"] = heatmap_resized
        result["target_class"] = target_class

        # Visualisasi overlay
        result["visualization"] = create_gradcam_visualization(
            image=result["image"],
            heatmap=heatmap_resized,
            detections=result["detections"],
            target_class=target_class,
        )

        # Generate heatmap untuk semua kelas
        if all_classes:
            heatmaps_all = {}
            for cls in range(NUM_CLASSES):
                hm = self.gradcam.generate(tensor, target_class=cls)
                hm_resized = cv2.resize(hm, (orig_w, orig_h),
                                        interpolation=cv2.INTER_LINEAR)
                heatmaps_all[cls] = hm_resized

            result["heatmaps_all"] = heatmaps_all
            result["comparison_grid"] = create_comparison_grid(
                image=result["image"],
                heatmaps=heatmaps_all,
                detections=result["detections"],
            )

        return result

    def save_results(
        self,
        result: Dict,
        output_dir: Union[str, Path],
        prefix: str = "result",
    ) -> Dict[str, str]:
        """
        Simpan semua hasil visualisasi ke file.

        Args:
            result: Output dari detect_with_gradcam().
            output_dir: Direktori output.
            prefix: Prefix nama file.

        Returns:
            Dictionary {nama: path_file}.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        saved = {}

        # Simpan visualisasi overlay
        if "visualization" in result:
            path = save_visualization(
                result["visualization"],
                output_dir / f"{prefix}_gradcam.jpg",
            )
            saved["visualization"] = path

        # Simpan grid perbandingan
        if "comparison_grid" in result:
            path = save_visualization(
                result["comparison_grid"],
                output_dir / f"{prefix}_comparison.jpg",
            )
            saved["comparison_grid"] = path

        # Simpan citra dengan deteksi saja
        if len(result["detections"]) > 0:
            det_img = draw_detections(result["image"], result["detections"])
            path = save_visualization(
                det_img,
                output_dir / f"{prefix}_detections.jpg",
            )
            saved["detections"] = path

        return saved

    def cleanup(self):
        """Bersihkan resources (hooks Grad-CAM)."""
        self.gradcam.remove_hooks()


def load_detector(
    checkpoint_path: Union[str, Path],
    backbone_name: str = "resnet50",
    device: Optional[torch.device] = None,
    **kwargs,
) -> DentalDetector:
    """
    Load model dari checkpoint dan buat DentalDetector.

    Args:
        checkpoint_path: Path ke file checkpoint (.pt).
        backbone_name: Varian backbone (akan di-override dari checkpoint).
        device: Device target.
        **kwargs: Argumen tambahan untuk DentalDetector.

    Returns:
        Instance DentalDetector siap pakai.
    """
    from model.yolov8_resnet import build_model

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    backbone = config.get("backbone", backbone_name)
    num_classes = config.get("num_classes", NUM_CLASSES)
    img_size = config.get("img_size", IMG_SIZE)
    reg_max = config.get("reg_max", 16)

    # Build model
    model = build_model(
        backbone_name=backbone,
        num_classes=num_classes,
        img_size=img_size,
        pretrained=False,
        reg_max=reg_max,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    return DentalDetector(model=model, device=device, **kwargs)


if __name__ == "__main__":
    from model.yolov8_resnet import build_model

    print("=== Test DentalDetector ===\n")

    model = build_model("resnet18", num_classes=3, pretrained=False)
    detector = DentalDetector(model=model, device=torch.device("cpu"))

    print(f"Device: {detector.device}")
    print(f"Conf threshold: {detector.conf_threshold}")
    print(f"NMS threshold: {detector.nms_threshold}")
    print("\nDentalDetector berhasil dibuat!")

    detector.cleanup()
