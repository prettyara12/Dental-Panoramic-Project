# ============================================================
# tests/test_ground_truth.py
# Unit tests untuk Fitur Ground Truth:
# 1. Parser file label YOLO
# 2. Generator visualisasi Ground Truth
# ============================================================

import sys
from pathlib import Path
import numpy as np
import math

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gradcam.inference import parse_yolo_labels
from gradcam.visualize import draw_ground_truth


def test_parse_yolo_labels_valid():
    """Uji parsing string anotasi YOLO ke koordinat piksel citra."""
    content = """
    0 0.5 0.5 0.2 0.4
    2 0.3 0.4 0.1 0.2
    """
    image_shape = (600, 800)  # H=600, W=800

    boxes = parse_yolo_labels(content, image_shape)
    assert len(boxes) == 2

    # Box 1: class 0, cx=400, cy=300, w=160, h=240 -> x1=320, y1=180, x2=480, y2=420
    b0 = boxes[0]
    assert b0["class_id"] == 0
    assert math.isclose(b0["bbox"][0], 320, abs_tol=1.0)
    assert math.isclose(b0["bbox"][1], 180, abs_tol=1.0)
    assert math.isclose(b0["bbox"][2], 480, abs_tol=1.0)
    assert math.isclose(b0["bbox"][3], 420, abs_tol=1.0)

    # Box 2: class 2
    b1 = boxes[1]
    assert b1["class_id"] == 2


def test_parse_yolo_labels_empty_or_invalid():
    """Uji penanganan file label kosong atau berformat tidak valid."""
    assert parse_yolo_labels("", (600, 800)) == []
    assert parse_yolo_labels("invalid line format here", (600, 800)) == []
    assert parse_yolo_labels(None, (600, 800)) == []


def test_draw_ground_truth():
    """Uji fungsi rendering citra Ground Truth."""
    dummy_img = np.ones((600, 800, 3), dtype=np.uint8) * 128
    boxes = [
        {"class_id": 0, "bbox": [100, 100, 250, 250]},
        {"class_id": 11, "bbox": [300, 300, 450, 450]},
    ]
    class_names = {0: "Caries", 11: "impacted tooth"}

    # All classes
    rendered = draw_ground_truth(dummy_img, boxes, class_names)
    assert isinstance(rendered, np.ndarray)
    assert rendered.shape[0] >= 600
    assert rendered.shape[1] == 800
    assert rendered.shape[2] == 3

    # Filtered class
    rendered_single = draw_ground_truth(dummy_img, boxes, class_names, target_class=11)
    assert isinstance(rendered_single, np.ndarray)


def test_resolve_ground_truth_label_auto_search():
    """Uji resolusi otomatis label Ground Truth dari subdirektori assets/labels."""
    from app.services.detection_service import resolve_ground_truth_label

    # Uji citra yang ada di dataset assets/images dan assets/labels
    test_img = "app/static/uploads/00_Caries_1.png"
    resolved = resolve_ground_truth_label(test_img)
    assert resolved is not None, "Gagal menemukan 00_Caries_1.txt di assets/labels/00_Caries/"
    assert resolved.name == "00_Caries_1.txt"
    assert resolved.is_file()


def test_save_new_ground_truth_label(tmp_path=None):
    """Uji helper penyimpanan label baru oleh dokter."""
    from app.services.detection_service import save_new_ground_truth_label, resolve_ground_truth_label

    dummy_content = "0 0.5 0.5 0.2 0.3\n"
    # Simpan untuk citra uji baru
    saved_path = save_new_ground_truth_label("test_doctor_patient_001.png", dummy_content)
    try:
        assert saved_path.is_file()
        assert saved_path.name == "test_doctor_patient_001.txt"

        # Pastikan resolve_ground_truth_label dapat langsung menemukannya
        found = resolve_ground_truth_label("uploads/test_doctor_patient_001.png")
        assert found is not None
        assert found.resolve() == saved_path.resolve()
    finally:
        # Bersihkan file uji
        if saved_path.exists():
            saved_path.unlink()


if __name__ == "__main__":
    test_parse_yolo_labels_valid()
    test_parse_yolo_labels_empty_or_invalid()
    test_draw_ground_truth()
    test_resolve_ground_truth_label_auto_search()
    test_save_new_ground_truth_label()
    print("ALL GROUND TRUTH TESTS PASSED!")

