# ============================================================
# app/services/detection_service.py
# Service untuk menjalankan deteksi penyakit gigi.
# Wraps DentalDetector untuk penggunaan di Flask routes.
# ============================================================

import uuid
import time
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from configs.config import (
    CHECKPOINTS_DIR, UPLOAD_FOLDER,
    IMG_SIZE, NUM_CLASSES, CLASS_NAMES,
    CONFIDENCE_THRESHOLD, NMS_THRESHOLD,
    DEFAULT_BACKBONE,
)
from model.yolov8_resnet import build_model
from gradcam.inference import DentalDetector
from gradcam.visualize import save_visualization


class DetectionService:
    """
    Service layer untuk deteksi penyakit gigi.

    Mengelola model loading, inference, dan penyimpanan hasil.
    Singleton pattern — satu instance per aplikasi Flask.

    Args:
        checkpoint_path: Path ke file checkpoint model.
        device: Device target. None = auto.
        backbone: Varian backbone (override jika tidak ada checkpoint).
    """

    _instance: Optional["DetectionService"] = None

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[torch.device] = None,
        backbone: str = DEFAULT_BACKBONE,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.model = None
        self.detector = None
        self.is_loaded = False

        # Load model
        self._load_model(checkpoint_path, backbone)

    def _load_model(self, checkpoint_path: Optional[str], backbone: str):
        """Load model dari checkpoint atau buat baru."""
        try:
            if checkpoint_path and Path(checkpoint_path).exists():
                # Load dari checkpoint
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
                # Buat model baru (untuk demo/testing)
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
            self.is_loaded = False

    def run_detection(
        self,
        image_path: str,
        with_gradcam: bool = True,
        target_class: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Jalankan deteksi pada satu citra.

        Args:
            image_path: Path ke file citra yang di-upload.
            with_gradcam: Sertakan Grad-CAM heatmap.
            target_class: Kelas target Grad-CAM.

        Returns:
            Dictionary hasil deteksi.
        """
        if not self.is_loaded:
            return {
                "success": False,
                "error": "Model belum di-load",
                "detections": [],
            }

        try:
            start_time = time.time()

            if with_gradcam:
                result = self.detector.detect_with_gradcam(
                    image_path,
                    target_class=target_class,
                    all_classes=True,
                )
            else:
                result = self.detector.detect(image_path)

            inference_time = time.time() - start_time

            # Simpan visualisasi
            result_id = str(uuid.uuid4())[:8]
            output_dir = UPLOAD_FOLDER / "results" / result_id
            output_dir.mkdir(parents=True, exist_ok=True)

            saved_files = {}

            if with_gradcam and "visualization" in result:
                saved_files = self.detector.save_results(
                    result, output_dir, prefix="result"
                )

            # Format deteksi untuk response
            detections_list = []
            if len(result["detections"]) > 0:
                for det in result["detections"]:
                    x1, y1, x2, y2, score, cls_id = det
                    cls_id = int(cls_id)
                    detections_list.append({
                        "class_id": cls_id,
                        "class_name": CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}",
                        "confidence": float(score),
                        "bbox": {
                            "x1": float(x1),
                            "y1": float(y1),
                            "x2": float(x2),
                            "y2": float(y2),
                        },
                    })

            return {
                "success": True,
                "result_id": result_id,
                "num_detections": len(detections_list),
                "detections": detections_list,
                "classes_found": result.get("classes_found", []),
                "inference_time": round(inference_time, 3),
                "saved_files": saved_files,
                "image_shape": list(result["image"].shape[:2]),
            }

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "detections": [],
            }

    @classmethod
    def get_instance(cls) -> "DetectionService":
        """Dapatkan singleton instance."""
        if cls._instance is None:
            checkpoint = CHECKPOINTS_DIR / "best.pt"
            cls._instance = cls(
                checkpoint_path=str(checkpoint) if checkpoint.exists() else None,
            )
        return cls._instance

    def cleanup(self):
        """Bersihkan resources."""
        if self.detector:
            self.detector.cleanup()
