# ============================================================
# tests/test_phase1.py
# Unit tests untuk Fase 1: Preprocessing, Augmentasi, Dataset
#
# Jalankan: python -m pytest tests/test_phase1.py -v
# atau    : python tests/test_phase1.py
# ============================================================

import sys
import tempfile
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import pytest

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.preprocessing import (
    load_image,
    letterbox,
    normalize,
    to_tensor,
    add_batch_dim,
    preprocess,
    yolo_to_xyxy,
    xyxy_to_yolo,
    scale_boxes_to_original,
)
from model.augmentation import (
    get_train_augmentation,
    get_val_augmentation,
    apply_augmentation,
)
from model.dataset import DentalDataset, collate_fn


# ============================================================
# Fixtures — Data dummy untuk testing
# ============================================================

@pytest.fixture
def sample_image_rgb():
    """Buat citra dummy RGB 480x640 (landscape)."""
    return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_tall():
    """Buat citra dummy RGB 800x400 (portrait/tall)."""
    return np.random.randint(0, 255, (800, 400, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_square():
    """Buat citra dummy RGB 640x640 (square)."""
    return np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)


@pytest.fixture
def sample_bboxes():
    """Bounding box YOLO format (normalized)."""
    return np.array([
        [0.5, 0.5, 0.2, 0.3],   # Center object
        [0.1, 0.1, 0.05, 0.05], # Small object top-left
        [0.9, 0.9, 0.1, 0.1],   # Object bottom-right
    ], dtype=np.float32)


@pytest.fixture
def sample_class_ids():
    """Class IDs untuk 3 bbox."""
    return np.array([0, 1, 2], dtype=np.int64)


@pytest.fixture
def temp_dataset_dir():
    """
    Buat dataset YOLO dummy di temporary directory.
    Menghasilkan 12 citra dengan label acak (4 per kelas).
    """
    tmpdir = Path(tempfile.mkdtemp(prefix="dental_test_"))

    images_dir = tmpdir / "images"
    labels_dir = tmpdir / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    class_names = ["dental_caries", "periapical_lesion", "impacted_tooth"]

    for i in range(12):
        # Buat citra dummy dengan ukuran bervariasi
        h = np.random.randint(300, 800)
        w = np.random.randint(300, 800)
        img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

        img_name = f"test_img_{i:04d}.jpg"
        cv2.imwrite(str(images_dir / img_name), img)

        # Buat label — kelas dominan bergilir (untuk test stratified)
        dominant_class = i % 3
        label_name = f"test_img_{i:04d}.txt"

        with open(labels_dir / label_name, "w") as f:
            # 1-3 bounding box per citra
            num_bboxes = np.random.randint(1, 4)
            for j in range(num_bboxes):
                cls = dominant_class if j == 0 else np.random.randint(0, 3)
                x_c = np.random.uniform(0.1, 0.9)
                y_c = np.random.uniform(0.1, 0.9)
                bw = np.random.uniform(0.05, 0.3)
                bh = np.random.uniform(0.05, 0.3)
                f.write(f"{cls} {x_c:.6f} {y_c:.6f} {bw:.6f} {bh:.6f}\n")

    yield tmpdir

    # Cleanup
    shutil.rmtree(tmpdir)


# ============================================================
# Tests — Preprocessing
# ============================================================

class TestLoadImage:
    """Test load_image function."""

    def test_load_valid_image(self, tmp_path):
        """Load citra yang valid harus menghasilkan array RGB."""
        img = np.random.randint(0, 255, (100, 150, 3), dtype=np.uint8)
        path = tmp_path / "test.jpg"
        # OpenCV menyimpan dalam BGR, load_image konversi ke RGB
        cv2.imwrite(str(path), img)

        loaded = load_image(path)
        assert loaded.shape == (100, 150, 3)
        assert loaded.dtype == np.uint8

    def test_load_nonexistent_file(self):
        """Load file yang tidak ada harus raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_image("/nonexistent/path/image.jpg")

    def test_load_invalid_file(self, tmp_path):
        """Load file yang bukan citra harus raise ValueError."""
        path = tmp_path / "not_an_image.txt"
        path.write_text("this is not an image")
        with pytest.raises(ValueError):
            load_image(path)


class TestLetterbox:
    """Test letterbox resize function."""

    def test_output_shape(self, sample_image_rgb):
        """Output harus 640x640."""
        result, _, _ = letterbox(sample_image_rgb, target_size=640)
        assert result.shape == (640, 640, 3)

    def test_output_shape_tall(self, sample_image_tall):
        """Citra portrait juga harus menjadi 640x640."""
        result, _, _ = letterbox(sample_image_tall, target_size=640)
        assert result.shape == (640, 640, 3)

    def test_output_shape_square(self, sample_image_square):
        """Citra square juga harus menjadi 640x640."""
        result, _, _ = letterbox(sample_image_square, target_size=640)
        assert result.shape == (640, 640, 3)

    def test_aspect_ratio_preserved(self, sample_image_rgb):
        """Aspect ratio citra harus dipertahankan (ada padding)."""
        result, ratio, pad = letterbox(sample_image_rgb, target_size=640)
        # Untuk 480x640, ratio = 640/640 = 1.0 (width fit)
        # Height = 480 * 1.0 = 480, padding vertikal = (640-480)/2 = 80
        assert result.shape == (640, 640, 3)
        assert ratio > 0

    def test_custom_target_size(self, sample_image_rgb):
        """Test dengan target size non-default."""
        result, _, _ = letterbox(sample_image_rgb, target_size=320)
        assert result.shape == (320, 320, 3)

    def test_padding_color(self, sample_image_rgb):
        """Padding harus menggunakan warna yang ditentukan."""
        color = (0, 0, 0)  # Hitam
        result, _, (dw, dh) = letterbox(
            sample_image_rgb, target_size=640, color=color
        )
        # Cek area padding (jika ada)
        if dh > 0:
            top_pad = int(dh)
            if top_pad > 0:
                assert np.all(result[0, :, :] == 0)  # Baris pertama = padding


class TestNormalize:
    """Test normalisasi piksel."""

    def test_output_range(self, sample_image_rgb):
        """Output harus dalam range [0, 1]."""
        result = normalize(sample_image_rgb)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_output_dtype(self, sample_image_rgb):
        """Output harus float32."""
        result = normalize(sample_image_rgb)
        assert result.dtype == np.float32

    def test_zero_image(self):
        """Citra hitam (semua 0) → tetap 0."""
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        result = normalize(img)
        assert np.all(result == 0.0)

    def test_max_image(self):
        """Citra putih (semua 255) → semua 1.0."""
        img = np.full((10, 10, 3), 255, dtype=np.uint8)
        result = normalize(img)
        assert np.allclose(result, 1.0)


class TestToTensor:
    """Test konversi numpy → tensor."""

    def test_output_shape(self):
        """HWC (640,640,3) → CHW (3,640,640)."""
        img = np.random.rand(640, 640, 3).astype(np.float32)
        tensor = to_tensor(img)
        assert tensor.shape == (3, 640, 640)

    def test_output_type(self):
        """Output harus torch.float32."""
        img = np.random.rand(100, 100, 3).astype(np.float32)
        tensor = to_tensor(img)
        assert tensor.dtype == torch.float32


class TestAddBatchDim:
    """Test penambahan dimensi batch."""

    def test_batch_dim(self):
        """(3,640,640) → (1,3,640,640)."""
        tensor = torch.rand(3, 640, 640)
        batched = add_batch_dim(tensor)
        assert batched.shape == (1, 3, 640, 640)


class TestPreprocess:
    """Test pipeline preprocessing end-to-end."""

    def test_full_pipeline(self, tmp_path):
        """Pipeline lengkap harus menghasilkan tensor [1,3,640,640]."""
        img = np.random.randint(0, 255, (300, 500, 3), dtype=np.uint8)
        path = tmp_path / "test.jpg"
        cv2.imwrite(str(path), img)

        tensor, meta = preprocess(path, img_size=640)

        assert tensor.shape == (1, 3, 640, 640)
        assert tensor.dtype == torch.float32
        assert tensor.min() >= 0.0
        assert tensor.max() <= 1.0
        assert meta["original_shape"] == (300, 500)
        assert "ratio" in meta
        assert "padding" in meta

    def test_no_batch_dim(self, tmp_path):
        """Tanpa batch dim harus menghasilkan (3,640,640)."""
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        path = tmp_path / "test.png"
        cv2.imwrite(str(path), img)

        tensor, _ = preprocess(path, img_size=640, add_batch=False)
        assert tensor.shape == (3, 640, 640)


# ============================================================
# Tests — Coordinate Conversion
# ============================================================

class TestCoordinateConversion:
    """Test konversi koordinat YOLO ↔ xyxy."""

    def test_yolo_to_xyxy(self):
        """Konversi YOLO → xyxy harus benar."""
        # Center (0.5, 0.5), size (0.2, 0.4) pada gambar 100x200
        boxes = np.array([[0.5, 0.5, 0.2, 0.4]], dtype=np.float32)
        result = yolo_to_xyxy(boxes, img_width=100, img_height=200)

        # x1=50-10=40, y1=100-40=60, x2=50+10=60, y2=100+40=140
        expected = np.array([[40, 60, 60, 140]], dtype=np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-4)

    def test_xyxy_to_yolo(self):
        """Konversi xyxy → YOLO harus benar."""
        boxes = np.array([[40, 60, 60, 140]], dtype=np.float32)
        result = xyxy_to_yolo(boxes, img_width=100, img_height=200)

        expected = np.array([[0.5, 0.5, 0.2, 0.4]], dtype=np.float32)
        np.testing.assert_allclose(result, expected, atol=1e-4)

    def test_roundtrip(self, sample_bboxes):
        """YOLO → xyxy → YOLO harus menghasilkan nilai yang sama."""
        w, h = 640, 480
        xyxy = yolo_to_xyxy(sample_bboxes, w, h)
        roundtrip = xyxy_to_yolo(xyxy, w, h)
        np.testing.assert_allclose(roundtrip, sample_bboxes, atol=1e-4)

    def test_empty_boxes(self):
        """Konversi array kosong harus menghasilkan array kosong."""
        empty = np.zeros((0, 4), dtype=np.float32)
        assert len(yolo_to_xyxy(empty, 640, 640)) == 0
        assert len(xyxy_to_yolo(empty, 640, 640)) == 0


# ============================================================
# Tests — Augmentasi
# ============================================================

class TestAugmentation:
    """Test modul augmentasi."""

    def test_train_augmentation_output_shape(
        self, sample_image_square, sample_bboxes, sample_class_ids
    ):
        """Augmentasi training harus mempertahankan shape citra."""
        aug = get_train_augmentation(img_size=640)
        result = apply_augmentation(
            sample_image_square, sample_bboxes, sample_class_ids, aug
        )
        assert result["image"].shape == (640, 640, 3)

    def test_val_augmentation_no_change(
        self, sample_image_square, sample_bboxes, sample_class_ids
    ):
        """Augmentasi val tidak boleh mengubah citra."""
        aug = get_val_augmentation(img_size=640)
        result = apply_augmentation(
            sample_image_square, sample_bboxes, sample_class_ids, aug
        )
        np.testing.assert_array_equal(result["image"], sample_image_square)

    def test_bbox_format_preserved(
        self, sample_image_square, sample_bboxes, sample_class_ids
    ):
        """Bounding box harus tetap dalam range [0, 1] setelah augmentasi."""
        aug = get_train_augmentation(img_size=640)
        result = apply_augmentation(
            sample_image_square, sample_bboxes, sample_class_ids, aug
        )
        if len(result["bboxes"]) > 0:
            assert result["bboxes"].min() >= 0.0
            assert result["bboxes"].max() <= 1.0

    def test_empty_bboxes(self, sample_image_square):
        """Augmentasi harus handle citra tanpa bbox."""
        aug = get_train_augmentation(img_size=640)
        empty_bboxes = np.zeros((0, 4), dtype=np.float32)
        empty_labels = np.zeros(0, dtype=np.int64)
        result = apply_augmentation(
            sample_image_square, empty_bboxes, empty_labels, aug
        )
        assert result["image"].shape == (640, 640, 3)
        assert len(result["bboxes"]) == 0


# ============================================================
# Tests — Dataset
# ============================================================

class TestDentalDataset:
    """Test DentalDataset class."""

    def test_dataset_length(self, temp_dataset_dir):
        """Dataset harus memiliki jumlah sample yang benar."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        assert len(ds) == 12

    def test_getitem_output_keys(self, temp_dataset_dir):
        """__getitem__ harus mengembalikan dict dengan key yang benar."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        sample = ds[0]
        expected_keys = {"image", "bboxes", "class_ids", "image_path",
                         "original_shape", "num_objects"}
        assert set(sample.keys()) == expected_keys

    def test_image_tensor_shape(self, temp_dataset_dir):
        """Tensor citra harus (3, 640, 640)."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        sample = ds[0]
        assert sample["image"].shape == (3, 640, 640)
        assert sample["image"].dtype == torch.float32

    def test_image_value_range(self, temp_dataset_dir):
        """Nilai piksel tensor harus dalam [0, 1]."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        sample = ds[0]
        assert sample["image"].min() >= 0.0
        assert sample["image"].max() <= 1.0

    def test_bbox_range(self, temp_dataset_dir):
        """Bounding box harus dalam range [0, 1]."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        sample = ds[0]
        if sample["num_objects"] > 0:
            assert sample["bboxes"].min() >= 0.0
            assert sample["bboxes"].max() <= 1.0

    def test_class_ids_range(self, temp_dataset_dir):
        """Class IDs harus dalam range [0, NUM_CLASSES)."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        for i in range(len(ds)):
            sample = ds[i]
            if sample["num_objects"] > 0:
                assert sample["class_ids"].min() >= 0
                assert sample["class_ids"].max() < 3

    def test_class_distribution(self, temp_dataset_dir):
        """get_class_distribution harus mengembalikan distribusi yang valid."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        dist = ds.get_class_distribution()
        assert isinstance(dist, dict)
        assert len(dist) == 3  # 3 kelas

    def test_empty_directory_raises(self, tmp_path):
        """Direktori kosong harus raise RuntimeError."""
        empty_dir = tmp_path / "empty_images"
        empty_dir.mkdir()
        label_dir = tmp_path / "empty_labels"
        label_dir.mkdir()

        with pytest.raises(RuntimeError):
            DentalDataset(
                images_dir=str(empty_dir),
                labels_dir=str(label_dir),
                img_size=640,
                mode="val",
            )


class TestCollateFn:
    """Test custom collate function."""

    def test_collate_output_keys(self, temp_dataset_dir):
        """collate_fn harus menghasilkan dict dengan key yang benar."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        batch = [ds[i] for i in range(4)]
        collated = collate_fn(batch)

        expected_keys = {"images", "targets", "image_paths",
                         "original_shapes", "num_objects"}
        assert set(collated.keys()) == expected_keys

    def test_collate_images_shape(self, temp_dataset_dir):
        """Batch images harus (B, 3, 640, 640)."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        batch = [ds[i] for i in range(4)]
        collated = collate_fn(batch)

        assert collated["images"].shape == (4, 3, 640, 640)

    def test_collate_targets_format(self, temp_dataset_dir):
        """Targets harus shape (N, 6): [batch_idx, cls, x, y, w, h]."""
        ds = DentalDataset(
            images_dir=str(temp_dataset_dir / "images"),
            labels_dir=str(temp_dataset_dir / "labels"),
            img_size=640,
            mode="val",
        )
        batch = [ds[i] for i in range(4)]
        collated = collate_fn(batch)

        assert collated["targets"].shape[1] == 6
        # batch_idx harus dalam [0, 3]
        if len(collated["targets"]) > 0:
            assert collated["targets"][:, 0].min() >= 0
            assert collated["targets"][:, 0].max() <= 3


# ============================================================
# Runner
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
