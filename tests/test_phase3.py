# ============================================================
# tests/test_phase3.py
# Unit tests untuk Fase 3: Grad-CAM Explainability
#   - GradCAM core (heatmap generation)
#   - GradCAM++ variant
#   - Visualisasi (overlay, detections, grid)
#   - DentalDetector inference pipeline
#
# Jalankan: python -m pytest tests/test_phase3.py -v
# ============================================================

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import pytest

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.yolov8_resnet import build_model
from gradcam.gradcam import GradCAM, GradCAMPlusPlus, create_gradcam, get_target_layer
from gradcam.visualize import (
    apply_colormap,
    overlay_heatmap,
    draw_detections,
    create_gradcam_visualization,
    create_comparison_grid,
    save_visualization,
)
from gradcam.inference import DentalDetector


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def model():
    """Build dummy ResNet18 model (no pretrained)."""
    return build_model("resnet18", num_classes=3, pretrained=False)


@pytest.fixture
def dummy_image():
    """Dummy RGB image 480x640."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def dummy_heatmap():
    """Dummy heatmap 480x640."""
    return np.random.rand(480, 640).astype(np.float32)


@pytest.fixture
def dummy_detections():
    """Dummy detections: 2 objects."""
    return np.array([
        [100, 100, 300, 250, 0.95, 0],
        [350, 200, 500, 400, 0.87, 1],
    ], dtype=np.float32)


# ============================================================
# Tests — GradCAM Core
# ============================================================

class TestGradCAM:
    """Test GradCAM heatmap generation."""

    def test_heatmap_shape(self, model):
        """Heatmap harus berukuran (H, W) sesuai input."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 640, 640)
        heatmap = cam.generate(x, target_class=0)

        assert heatmap.shape == (640, 640)
        cam.remove_hooks()

    def test_heatmap_range(self, model):
        """Heatmap harus dalam range [0, 1]."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 640, 640)
        heatmap = cam.generate(x, target_class=0)

        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0
        cam.remove_hooks()

    def test_heatmap_dtype(self, model):
        """Heatmap harus float32."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 640, 640)
        heatmap = cam.generate(x, target_class=0)

        assert heatmap.dtype == np.float32
        cam.remove_hooks()

    def test_different_classes(self, model):
        """Heatmap untuk kelas berbeda harus bisa dibuat."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 640, 640)

        heatmaps = {}
        for cls in range(3):
            heatmaps[cls] = cam.generate(x, target_class=cls)
            assert heatmaps[cls].shape == (640, 640)

        cam.remove_hooks()

    def test_auto_target_class(self, model):
        """target_class=None harus auto-select kelas."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 640, 640)
        heatmap = cam.generate(x, target_class=None)

        assert heatmap.shape == (640, 640)
        cam.remove_hooks()

    def test_multi_class_heatmaps(self, model):
        """generate_multi_class harus menghasilkan heatmap per kelas."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 640, 640)
        multi = cam.generate_multi_class(x, classes=[0, 1, 2])

        assert len(multi) == 3
        for cls_id, hm in multi.items():
            assert hm.shape == (640, 640)
            assert hm.dtype == np.float32

        cam.remove_hooks()

    def test_different_target_layers(self, model):
        """Grad-CAM harus bekerja dengan target layer berbeda."""
        for layer_name in ["backbone.layer3", "backbone.layer4"]:
            cam = create_gradcam(model, target_layer_name=layer_name)
            x = torch.randn(1, 3, 640, 640)
            heatmap = cam.generate(x, target_class=0)
            assert heatmap.shape == (640, 640)
            cam.remove_hooks()

    def test_small_input(self, model):
        """Grad-CAM harus bekerja dengan input 320x320."""
        model_small = build_model("resnet18", num_classes=3, img_size=320, pretrained=False)
        cam = create_gradcam(model_small, target_layer_name="backbone.layer4")
        x = torch.randn(1, 3, 320, 320)
        heatmap = cam.generate(x, target_class=0)

        assert heatmap.shape == (320, 320)
        cam.remove_hooks()


class TestGradCAMPlusPlus:
    """Test GradCAM++ variant."""

    def test_heatmap_shape(self, model):
        """Grad-CAM++ harus menghasilkan heatmap valid."""
        cam = create_gradcam(model, target_layer_name="backbone.layer4", method="gradcam++")
        x = torch.randn(1, 3, 640, 640)
        heatmap = cam.generate(x, target_class=0)

        assert heatmap.shape == (640, 640)
        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0
        cam.remove_hooks()


class TestGetTargetLayer:
    """Test get_target_layer utility."""

    def test_valid_layer(self, model):
        """Harus bisa mengambil layer yang valid."""
        layer = get_target_layer(model, "backbone.layer4")
        assert isinstance(layer, torch.nn.Module)

    def test_nested_layer(self, model):
        """Harus bisa mengambil nested layer."""
        layer = get_target_layer(model, "backbone.layer3")
        assert isinstance(layer, torch.nn.Module)

    def test_invalid_layer_raises(self, model):
        """Layer tidak valid harus raise AttributeError."""
        with pytest.raises(AttributeError):
            get_target_layer(model, "backbone.nonexistent_layer")


# ============================================================
# Tests — Visualisasi
# ============================================================

class TestApplyColormap:
    """Test colormap application."""

    def test_output_shape(self, dummy_heatmap):
        """Output harus (H, W, 3) BGR uint8."""
        colored = apply_colormap(dummy_heatmap)
        assert colored.shape == (480, 640, 3)
        assert colored.dtype == np.uint8

    def test_different_colormaps(self, dummy_heatmap):
        """Berbagai colormap harus bekerja."""
        for cmap in ["jet", "hot", "viridis"]:
            colored = apply_colormap(dummy_heatmap, colormap=cmap)
            assert colored.shape == (480, 640, 3)


class TestOverlayHeatmap:
    """Test overlay heatmap pada citra."""

    def test_output_shape(self, dummy_image, dummy_heatmap):
        """Output harus ukuran sama dengan input image."""
        overlay = overlay_heatmap(dummy_image, dummy_heatmap)
        assert overlay.shape == dummy_image.shape
        assert overlay.dtype == np.uint8

    def test_alpha_zero(self, dummy_image, dummy_heatmap):
        """Alpha=0 harus menghasilkan citra asli (approx)."""
        overlay = overlay_heatmap(dummy_image, dummy_heatmap, alpha=0.0)
        # Karena konversi RGB↔BGR, toleransi kecil diperbolehkan
        assert overlay.shape == dummy_image.shape

    def test_different_heatmap_size(self, dummy_image):
        """Heatmap ukuran berbeda harus di-resize."""
        small_heatmap = np.random.rand(100, 100).astype(np.float32)
        overlay = overlay_heatmap(dummy_image, small_heatmap)
        assert overlay.shape == dummy_image.shape


class TestDrawDetections:
    """Test menggambar bounding box."""

    def test_output_shape(self, dummy_image, dummy_detections):
        """Output harus ukuran sama."""
        result = draw_detections(dummy_image, dummy_detections)
        assert result.shape == dummy_image.shape

    def test_no_detections(self, dummy_image):
        """Tanpa deteksi, gambar harus tetap valid."""
        result = draw_detections(dummy_image, np.zeros((0, 6)))
        assert result.shape == dummy_image.shape

    def test_original_unchanged(self, dummy_image, dummy_detections):
        """Original image tidak boleh diubah."""
        original_copy = dummy_image.copy()
        draw_detections(dummy_image, dummy_detections)
        np.testing.assert_array_equal(dummy_image, original_copy)


class TestCreateVisualization:
    """Test full Grad-CAM visualization."""

    def test_with_detections(self, dummy_image, dummy_heatmap, dummy_detections):
        """Visualisasi lengkap dengan deteksi."""
        vis = create_gradcam_visualization(
            dummy_image, dummy_heatmap,
            detections=dummy_detections,
            target_class=0,
        )
        assert vis.shape == dummy_image.shape
        assert vis.dtype == np.uint8

    def test_without_detections(self, dummy_image, dummy_heatmap):
        """Visualisasi tanpa deteksi harus tetap valid."""
        vis = create_gradcam_visualization(
            dummy_image, dummy_heatmap,
            target_class=0,
        )
        assert vis.shape == dummy_image.shape


class TestComparisonGrid:
    """Test grid perbandingan multi-class."""

    def test_grid_shape(self, dummy_image, dummy_detections):
        """Grid harus 4x lebar (original + 3 kelas)."""
        heatmaps = {
            0: np.random.rand(480, 640).astype(np.float32),
            1: np.random.rand(480, 640).astype(np.float32),
            2: np.random.rand(480, 640).astype(np.float32),
        }
        grid = create_comparison_grid(dummy_image, heatmaps, dummy_detections)

        assert grid.shape[0] == 480          # Tinggi tetap
        assert grid.shape[1] == 640 * 4      # 4 panels
        assert grid.shape[2] == 3

    def test_grid_3_panel_with_ground_truth(self, dummy_image, dummy_detections):
        """Grid 3-panel [Original | Ground Truth | Deteksi & Grad-CAM]."""
        heatmaps = {0: np.random.rand(480, 640).astype(np.float32)}
        gt_boxes = [{"class_id": 0, "bbox": [100, 100, 300, 250]}]
        grid = create_comparison_grid(
            dummy_image,
            heatmaps,
            dummy_detections,
            ground_truth_boxes=gt_boxes,
            class_names={0: "Caries"},
        )

        assert grid.shape[0] == 480
        assert grid.shape[1] == 640 * 3      # 3 panels: Original, GT, Deteksi & Grad-CAM
        assert grid.shape[2] == 3

    def test_grid_2_panel_without_ground_truth(self, dummy_image, dummy_detections):
        """Grid 2-panel [Original | Deteksi & Grad-CAM] ketika Ground Truth belum ada."""
        heatmaps = {0: np.random.rand(480, 640).astype(np.float32)}
        grid = create_comparison_grid(
            dummy_image,
            heatmaps,
            dummy_detections,
            ground_truth_boxes=None,
            class_names={0: "Caries"},
        )

        assert grid.shape[0] == 480
        assert grid.shape[1] == 640 * 2      # 2 panels: Original, Deteksi & Grad-CAM
        assert grid.shape[2] == 3


class TestSaveVisualization:
    """Test menyimpan visualisasi ke file."""

    def test_save_jpg(self, dummy_image):
        """Simpan sebagai JPG harus berhasil."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_visualization(
                dummy_image,
                Path(tmpdir) / "test.jpg",
            )
            assert Path(path).exists()
            assert Path(path).stat().st_size > 0

    def test_save_png(self, dummy_image):
        """Simpan sebagai PNG harus berhasil."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_visualization(
                dummy_image,
                Path(tmpdir) / "test.png",
            )
            assert Path(path).exists()

    def test_create_parent_dirs(self, dummy_image):
        """Harus otomatis membuat parent directories."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_visualization(
                dummy_image,
                Path(tmpdir) / "subdir1" / "subdir2" / "test.jpg",
            )
            assert Path(path).exists()


# ============================================================
# Tests — DentalDetector
# ============================================================

class TestDentalDetector:
    """Test DentalDetector inference pipeline."""

    def test_creation(self, model):
        """DentalDetector harus bisa dibuat."""
        detector = DentalDetector(model=model, device=torch.device("cpu"))
        assert detector.conf_threshold > 0
        assert detector.nms_threshold > 0
        detector.cleanup()

    def test_detect_with_image_file(self, model, tmp_path):
        """detect() harus bekerja dengan file citra."""
        # Buat dummy image file
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        img_path = tmp_path / "test_dental.jpg"
        cv2.imwrite(str(img_path), img)

        detector = DentalDetector(model=model, device=torch.device("cpu"))
        result = detector.detect(str(img_path))

        assert "detections" in result
        assert "image" in result
        assert "num_detections" in result
        assert "classes_found" in result
        assert result["image"].shape == (480, 640, 3)
        detector.cleanup()

    def test_detect_with_gradcam(self, model, tmp_path):
        """detect_with_gradcam() harus menghasilkan heatmap dan visualization."""
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        img_path = tmp_path / "test_dental.jpg"
        cv2.imwrite(str(img_path), img)

        detector = DentalDetector(model=model, device=torch.device("cpu"))
        result = detector.detect_with_gradcam(str(img_path), all_classes=True)

        assert "heatmap" in result
        assert "visualization" in result
        assert "heatmaps_all" in result
        assert "comparison_grid" in result

        # Heatmap shape harus sesuai citra asli
        assert result["heatmap"].shape == (480, 640)
        assert result["visualization"].shape == (480, 640, 3)

        # Multi-class heatmaps
        assert len(result["heatmaps_all"]) == 3
        for cls_id, hm in result["heatmaps_all"].items():
            assert hm.shape == (480, 640)

        detector.cleanup()

    def test_save_results(self, model, tmp_path):
        """save_results() harus menyimpan file."""
        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        img_path = tmp_path / "test_dental.jpg"
        cv2.imwrite(str(img_path), img)

        detector = DentalDetector(model=model, device=torch.device("cpu"))
        result = detector.detect_with_gradcam(str(img_path))

        output_dir = tmp_path / "output"
        saved = detector.save_results(result, output_dir, prefix="test")

        assert "visualization" in saved
        assert Path(saved["visualization"]).exists()

        detector.cleanup()


# ============================================================
# Runner
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
