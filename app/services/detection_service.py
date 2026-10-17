# ============================================================
# app/services/detection_service.py
# Service untuk menjalankan deteksi penyakit gigi.
# Menggunakan library resmi Ultralytics YOLO dengan multi-backbone cache.
# ============================================================

import uuid
import time
from pathlib import Path
from typing import Optional, Dict, Any, List, Union


import torch
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ultralytics import YOLO
from configs.config import (
    CHECKPOINTS_DIR, UPLOAD_FOLDER,
    IMG_SIZE,
    CONFIDENCE_THRESHOLD, NMS_THRESHOLD,
    DEFAULT_BACKBONE, AVAILABLE_BACKBONES,
    GROUND_TRUTH_SEARCH_DIRS,
)
from gradcam.inference import DentalDetector, parse_yolo_labels
from gradcam.visualize import save_visualization, get_class_name


def resolve_ground_truth_label(
    image_path: Union[str, Path],
    explicit_label_path: Optional[Union[str, Path]] = None,
) -> Optional[Path]:
    """
    Cari berkas anotasi Ground Truth (.txt format YOLO):
    1. Cek explicit_label_path jika disediakan.
    2. Cek berkas dengan stem sama di folder yang sama dengan image_path.
    3. Cari di folder dataset pencarian (GROUND_TRUTH_SEARCH_DIRS):
       - Cek direct child search_dir / f"{stem}.txt"
       - Cek subdirektori 1-level search_dir / <folder> / f"{stem}.txt" (seperti di assets/labels/)
       - Fallback rglob jika berada di struktur bertingkat lain.

    Returns:
        Path ke file label yang ditemukan, atau None jika tidak ada.
    """
    if explicit_label_path:
        p = Path(explicit_label_path)
        if p.is_file() and p.stat().st_size > 0:
            return p

    img_p = Path(image_path)
    stem = img_p.stem

    # Cek di folder yang sama dengan citra
    sibling = img_p.parent / f"{stem}.txt"
    if sibling.is_file() and sibling.stat().st_size > 0:
        return sibling

    # Cek di direktori pencarian standar (misal assets/labels dan dataset/labels)
    for search_dir in GROUND_TRUTH_SEARCH_DIRS:
        if not search_dir.is_dir():
            continue

        # 1. Direct child
        cand = search_dir / f"{stem}.txt"
        if cand.is_file() and cand.stat().st_size > 0:
            return cand

        # 2. Subfolder 1-level (misal assets/labels/00_Caries/00_Caries_1.txt)
        cand_sub = list(search_dir.glob(f"*/{stem}.txt"))
        if cand_sub and cand_sub[0].is_file() and cand_sub[0].stat().st_size > 0:
            return cand_sub[0]

        # 3. Fallback rglob
        cand_rglob = list(search_dir.rglob(f"{stem}.txt"))
        if cand_rglob and cand_rglob[0].is_file() and cand_rglob[0].stat().st_size > 0:
            return cand_rglob[0]

    return None


def save_new_ground_truth_label(
    image_name: str,
    label_content: Union[str, bytes],
) -> Path:
    """
    Menyimpan berkas label anotasi Ground Truth (.txt YOLO) yang diunggah dokter:
    - Jika nama citra berawalan nama kelas (misal: 00_Caries_1.png), simpan ke subfolder kelas terkait
      di assets/labels/<subfolder>/<stem>.txt.
    - Jika tidak berawalan kelas, simpan langsung di assets/labels/<stem>.txt.

    Returns:
        Path ke berkas label yang berhasil disimpan secara permanen.
    """
    from configs.config import PROJECT_ROOT
    labels_root = PROJECT_ROOT / "assets" / "labels"
    labels_root.mkdir(parents=True, exist_ok=True)

    stem = Path(image_name).stem
    target_dir = labels_root

    # Cek apakah stem cocok dengan subdirektori kelas di assets/labels
    for sub in labels_root.iterdir():
        if sub.is_dir() and stem.lower().startswith(sub.name.lower()):
            target_dir = sub
            break

    target_path = target_dir / f"{stem}.txt"
    if isinstance(label_content, bytes):
        target_path.write_bytes(label_content)
    else:
        target_path.write_text(label_content, encoding="utf-8")

    return target_path



_CACHED_CLASSES: Optional[List[str]] = None


def get_available_classes() -> List[str]:
    """
    Mengambil daftar nama seluruh kelas patologi dan kondisi gigi langsung
    dari atribut model.names checkpoint Ultralytics YOLOv8 yang tersedia.

    Logika:
    1. Cek cache module-level _CACHED_CLASSES agar tidak me-reload model berulang kali.
    2. Muat checkpoint DEFAULT_BACKBONE (best_{DEFAULT_BACKBONE}.pt), atau
       fallback ke best.pt, atau file .pt pertama di CHECKPOINTS_DIR.
    3. Ekstrak nama kelas dari model.names, urutkan secara alfabetis (case-insensitive).
    4. Simpan ke cache dan kembalikan list nama kelas.

    Returns:
        List[str]: Daftar nama kelas terurut alfabetis.
    """
    global _CACHED_CLASSES
    if _CACHED_CLASSES is not None:
        return _CACHED_CLASSES

    ckpt_path = CHECKPOINTS_DIR / f"best_{DEFAULT_BACKBONE}.pt"
    if not ckpt_path.exists():
        alt_path = CHECKPOINTS_DIR / "best.pt"
        if alt_path.exists():
            ckpt_path = alt_path
        else:
            pt_files = sorted(list(CHECKPOINTS_DIR.glob("*.pt")))
            if pt_files:
                ckpt_path = pt_files[0]
            else:
                ckpt_path = None

    if ckpt_path and ckpt_path.exists():
        try:
            model = YOLO(str(ckpt_path))
            raw_names = model.names
            if isinstance(raw_names, dict):
                names_list = [str(v).strip() for v in raw_names.values()]
            else:
                names_list = [str(v).strip() for v in raw_names]

            _CACHED_CLASSES = sorted(list(set(names_list)), key=lambda s: s.lower())
            return _CACHED_CLASSES
        except Exception as e:
            print(f"[DetectionService] Gagal mengekstrak model.names dari {ckpt_path}: {e}")

    _CACHED_CLASSES = []
    return _CACHED_CLASSES


class DetectionService:
    """
    Service layer untuk deteksi penyakit gigi.

    Mengelola multi-model caching untuk varian ResNet backbone,
    inferensi berbasis Ultralytics YOLO, explainability Grad-CAM,
    dan penyimpanan artefak visualisasi.
    Singleton pattern — satu instance per aplikasi Flask.

    Args:
        device: Device target (cuda/cpu). None = auto.
        default_backbone: Varian backbone default.
    """

    _instance: Optional["DetectionService"] = None

    def __init__(
        self,
        device: Optional[torch.device] = None,
        default_backbone: str = DEFAULT_BACKBONE,
    ):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.device = device
        self.default_backbone = default_backbone

        # Dictionary cache untuk menyimpan instance model dan detector
        # Key: nama backbone (contoh: "resnet50", "resnet18")
        self.models: Dict[str, YOLO] = {}
        self.detectors: Dict[str, DentalDetector] = {}

        # Pastikan direktori checkpoints dan uploads tersedia
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

        # Coba preload default backbone jika checkpoint tersedia
        try:
            self.get_detector(self.default_backbone)
        except Exception as e:
            print(f"[DetectionService] Preload default backbone '{self.default_backbone}' ditunda: {e}")

    def get_detector(self, backbone_name: str) -> DentalDetector:
        """
        Dapatkan instance DentalDetector untuk varian backbone tertentu.
        
        Logika:
        a. Jika backbone_name sudah di-cache, kembalikan langsung.
        b. Jika belum, build path checkpoint: CHECKPOINTS_DIR / f"best_{backbone_name}.pt".
        c. Jika file tidak ditemukan, JANGAN fallback ke model acak — kembalikan error yang jelas.
        d. Jika ditemukan, load dengan model = YOLO(str(checkpoint_path)), simpan ke cache, kembalikan.

        Args:
            backbone_name: Nama varian backbone (misal: "resnet18", "resnet50").

        Returns:
            Instance DentalDetector siap pakai.

        Raises:
            FileNotFoundError: Jika checkpoint varian backbone tidak ditemukan.
        """
        backbone_name = backbone_name.lower().strip()

        # a. Cek cache
        if backbone_name in self.detectors:
            return self.detectors[backbone_name]

        # b. Build path checkpoint
        checkpoint_path = CHECKPOINTS_DIR / f"best_{backbone_name}.pt"
        if not checkpoint_path.exists():
            # Coba alternatif fallback nama umum jika default
            alt_path = CHECKPOINTS_DIR / "best.pt"
            if backbone_name == self.default_backbone and alt_path.exists():
                checkpoint_path = alt_path

        # c. Validasi keberadaan file
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint untuk varian '{backbone_name}' belum tersedia. "
                f"File '{checkpoint_path.name}' tidak ditemukan di {CHECKPOINTS_DIR}."
            )

        # d. Load dengan Ultralytics YOLO dan simpan ke cache
        print(f"[DetectionService] Memuat checkpoint Ultralytics: {checkpoint_path}")
        model = YOLO(str(checkpoint_path))
        detector = DentalDetector(
            model=model,
            device=self.device,
            conf_threshold=CONFIDENCE_THRESHOLD,
            nms_threshold=NMS_THRESHOLD,
        )

        self.models[backbone_name] = model
        self.detectors[backbone_name] = detector

        print(f"[DetectionService] Model '{backbone_name}' berhasil dimuat ({len(model.names)} kelas).")
        return detector

    def run_detection(
        self,
        image_path: str,
        backbone: str = DEFAULT_BACKBONE,
        with_gradcam: bool = True,
        target_class: Optional[int] = None,
        label_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """
        Jalankan deteksi pada satu citra.

        Args:
            image_path: Path ke file citra yang di-upload.
            backbone: Nama varian backbone model yang digunakan.
            with_gradcam: Sertakan Grad-CAM heatmap explainability.
            target_class: Kelas target Grad-CAM.
            label_path: Path opsional ke berkas label Ground Truth (.txt YOLO).

        Returns:
            Dictionary hasil deteksi dalam format standar sistem.
        """
        try:
            # Ambil detector sesuai backbone yang diminta
            detector = self.get_detector(backbone)
        except FileNotFoundError as fnf_err:
            return {
                "success": False,
                "error": str(fnf_err),
                "detections": [],
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Gagal memuat model ({backbone}): {str(e)}",
                "detections": [],
            }

        try:
            start_time = time.time()

            if with_gradcam:
                result = detector.detect_with_gradcam(
                    image_path,
                    target_class=target_class,
                    all_classes=True,
                )
            else:
                result = detector.detect(image_path)

            inference_time = time.time() - start_time
            result["original_image"] = Path(image_path).name

            # Cari dan parse Ground Truth label jika ada
            resolved_label = resolve_ground_truth_label(image_path, explicit_label_path=label_path)
            ground_truth_boxes = []
            if resolved_label:
                img_shape = result["image"].shape[:2]
                ground_truth_boxes = parse_yolo_labels(resolved_label, img_shape)
                result["ground_truth_boxes"] = ground_truth_boxes

            # Simpan visualisasi hasil
            result_id = str(uuid.uuid4())[:8]
            output_dir = UPLOAD_FOLDER / "results" / result_id
            output_dir.mkdir(parents=True, exist_ok=True)

            saved_files = {}
            if "image" in result:
                saved_files = detector.save_results(
                    result, output_dir, prefix="result"
                )

            # Format deteksi untuk response JSON (identik dengan format yang dipakai frontend)
            detections_list = []
            class_mapping = detector.class_names  # Dinamis dari model.names

            if len(result["detections"]) > 0:
                for det in result["detections"]:
                    x1, y1, x2, y2, score, cls_id = det
                    cls_id = int(cls_id)

                    # Ambil nama kelas dinamis dari model.names
                    if isinstance(class_mapping, dict):
                        class_name = class_mapping.get(cls_id, class_mapping.get(str(cls_id), f"class_{cls_id}"))
                    elif isinstance(class_mapping, (list, tuple)) and cls_id < len(class_mapping):
                        class_name = class_mapping[cls_id]
                    else:
                        class_name = f"class_{cls_id}"

                    detections_list.append({
                        "class_id": cls_id,
                        "class_name": str(class_name),
                        "confidence": float(score),
                        "bbox": {
                            "x1": float(x1),
                            "y1": float(y1),
                            "x2": float(x2),
                            "y2": float(y2),
                        },
                    })

            gt_classes_set = set()
            if ground_truth_boxes:
                for b in ground_truth_boxes:
                    gt_classes_set.add(get_class_name(class_mapping, int(b["class_id"])))

            return {
                "success": True,
                "result_id": result_id,
                "num_detections": len(detections_list),
                "detections": detections_list,
                "classes_found": result.get("classes_found", []),
                "inference_time": round(inference_time, 3),
                "saved_files": saved_files,
                "image_shape": list(result["image"].shape[:2]),
                "backbone": backbone,
                "has_ground_truth": bool(ground_truth_boxes),
                "ground_truth_count": len(ground_truth_boxes),
                "ground_truth_classes": sorted(list(gt_classes_set)),
            }


        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "detections": [],
            }

    @classmethod
    def get_instance(cls) -> "DetectionService":
        """Dapatkan singleton instance DetectionService."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def cleanup(self):
        """Bersihkan resources dan hooks dari semua model yang di-cache."""
        for detector in self.detectors.values():
            try:
                detector.cleanup()
            except Exception:
                pass
        self.detectors.clear()
        self.models.clear()
