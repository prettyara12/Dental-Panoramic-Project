# ============================================================
# tests/test_phase2.py
# Unit tests untuk Fase 2: Arsitektur Model
#   - Building blocks (ConvBnAct, Bottleneck, C2f, SPPF)
#   - ResNet Backbone (multi-scale features)
#   - PAN-FPN Neck (feature fusion)
#   - Detection Head (decoupled, DFL)
#   - Full model (forward, predict)
#   - Loss function (CIoU, BCE, DFL, TAL)
#
# Jalankan: python -m pytest tests/test_phase2.py -v
# ============================================================

import sys
from pathlib import Path

import numpy as np
import torch
import pytest

# Tambahkan root project ke sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model.blocks import ConvBnAct, Bottleneck, C2f, SPPF, Concat
from model.backbone.resnet import ResNetBackbone, build_backbone, RESNET_CHANNELS
from model.neck.pan_fpn import PANFPN, build_neck
from model.head.detect_head import DetectionHead, DFL, build_head
from model.yolov8_resnet import YOLOv8ResNet, build_model
from model.loss import bbox_ciou_loss, distribution_focal_loss, YOLOv8Loss


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def dummy_input():
    """Dummy input tensor (batch=2, 3 channels, 640x640)."""
    return torch.randn(2, 3, 640, 640)


@pytest.fixture
def dummy_input_small():
    """Dummy input tensor kecil untuk test cepat."""
    return torch.randn(1, 3, 320, 320)


@pytest.fixture
def dummy_targets():
    """Dummy targets format collate_fn: [batch_idx, cls, xc, yc, w, h]."""
    return torch.tensor([
        [0, 0, 0.5, 0.5, 0.2, 0.3],
        [0, 1, 0.3, 0.7, 0.1, 0.15],
        [0, 2, 0.8, 0.2, 0.15, 0.2],
        [1, 0, 0.4, 0.4, 0.25, 0.3],
        [1, 1, 0.6, 0.6, 0.1, 0.1],
    ], dtype=torch.float32)


# ============================================================
# Tests — Building Blocks
# ============================================================

class TestConvBnAct:
    """Test ConvBnAct building block."""

    def test_output_shape_1x1(self):
        """Conv 1x1 harus mempertahankan spatial dims."""
        cba = ConvBnAct(64, 128, kernel_size=1)
        x = torch.randn(1, 64, 40, 40)
        out = cba(x)
        assert out.shape == (1, 128, 40, 40)

    def test_output_shape_3x3(self):
        """Conv 3x3 dengan auto-padding harus mempertahankan spatial dims."""
        cba = ConvBnAct(64, 128, kernel_size=3)
        x = torch.randn(1, 64, 40, 40)
        out = cba(x)
        assert out.shape == (1, 128, 40, 40)

    def test_stride_downsamples(self):
        """Conv stride=2 harus halve spatial dims."""
        cba = ConvBnAct(64, 128, kernel_size=3, stride=2)
        x = torch.randn(1, 64, 40, 40)
        out = cba(x)
        assert out.shape == (1, 128, 20, 20)

    def test_no_activation(self):
        """act=False harus menggunakan Identity."""
        cba = ConvBnAct(64, 128, kernel_size=1, act=False)
        assert isinstance(cba.act, torch.nn.Identity)

    def test_no_bias(self):
        """Conv harus tidak punya bias (ada BatchNorm)."""
        cba = ConvBnAct(64, 128, kernel_size=1)
        assert cba.conv.bias is None


class TestBottleneck:
    """Test Bottleneck block."""

    def test_output_shape_with_shortcut(self):
        """Dengan shortcut, in_ch == out_ch, shape dipertahankan."""
        bn = Bottleneck(128, 128, shortcut=True)
        x = torch.randn(1, 128, 40, 40)
        out = bn(x)
        assert out.shape == (1, 128, 40, 40)

    def test_shortcut_active(self):
        """Shortcut aktif ketika in_ch == out_ch."""
        bn = Bottleneck(128, 128, shortcut=True)
        assert bn.use_shortcut is True

    def test_shortcut_disabled_when_channels_differ(self):
        """Shortcut dinonaktifkan jika channel berbeda."""
        bn = Bottleneck(128, 256, shortcut=True)
        assert bn.use_shortcut is False

    def test_no_shortcut(self):
        """shortcut=False harus disable shortcut."""
        bn = Bottleneck(128, 128, shortcut=False)
        assert bn.use_shortcut is False


class TestC2f:
    """Test C2f (Cross Stage Partial v2) block."""

    def test_output_shape_n1(self):
        """C2f n=1 harus menghasilkan output channel yang benar."""
        c2f = C2f(128, 256, n=1)
        x = torch.randn(1, 128, 40, 40)
        out = c2f(x)
        assert out.shape == (1, 256, 40, 40)

    def test_output_shape_n3(self):
        """C2f n=3 harus bekerja."""
        c2f = C2f(256, 256, n=3)
        x = torch.randn(1, 256, 40, 40)
        out = c2f(x)
        assert out.shape == (1, 256, 40, 40)

    def test_different_in_out_channels(self):
        """C2f harus bekerja dengan in != out channels."""
        c2f = C2f(512, 256, n=2)
        x = torch.randn(1, 512, 20, 20)
        out = c2f(x)
        assert out.shape == (1, 256, 20, 20)


class TestSPPF:
    """Test SPPF (Spatial Pyramid Pooling Fast)."""

    def test_output_shape(self):
        """Output harus channel yang benar, spatial dipertahankan."""
        sppf = SPPF(512, 512)
        x = torch.randn(1, 512, 20, 20)
        out = sppf(x)
        assert out.shape == (1, 512, 20, 20)

    def test_different_channels(self):
        """SPPF harus bekerja dengan channel berbeda."""
        sppf = SPPF(1024, 512)
        x = torch.randn(1, 1024, 20, 20)
        out = sppf(x)
        assert out.shape == (1, 512, 20, 20)


class TestConcat:
    """Test Concat layer."""

    def test_concat_channels(self):
        """Concat di dim=1 (channel)."""
        concat = Concat(dim=1)
        a = torch.randn(1, 64, 40, 40)
        b = torch.randn(1, 128, 40, 40)
        out = concat([a, b])
        assert out.shape == (1, 192, 40, 40)


# ============================================================
# Tests — Backbone
# ============================================================

class TestResNetBackbone:
    """Test ResNet backbone."""

    def test_resnet18_output_shapes(self):
        """ResNet18 harus menghasilkan 3 feature maps."""
        backbone = build_backbone("resnet18", pretrained=False)
        x = torch.randn(1, 3, 640, 640)
        features = backbone(x)

        assert len(features) == 3
        assert features[0].shape == (1, 128, 80, 80)   # C3, stride 8
        assert features[1].shape == (1, 256, 40, 40)   # C4, stride 16
        assert features[2].shape == (1, 512, 20, 20)   # C5, stride 32

    def test_resnet50_output_shapes(self):
        """ResNet50 harus menghasilkan 3 feature maps."""
        backbone = build_backbone("resnet50", pretrained=False)
        x = torch.randn(1, 3, 640, 640)
        features = backbone(x)

        assert len(features) == 3
        assert features[0].shape == (1, 512, 80, 80)
        assert features[1].shape == (1, 1024, 40, 40)
        assert features[2].shape == (1, 2048, 20, 20)

    def test_channel_adapter(self):
        """Channel adapter harus menyesuaikan output channels."""
        backbone = build_backbone(
            "resnet50", pretrained=False,
            out_channels=[256, 512, 1024]
        )
        x = torch.randn(1, 3, 640, 640)
        features = backbone(x)

        assert features[0].shape[1] == 256
        assert features[1].shape[1] == 512
        assert features[2].shape[1] == 1024

    def test_freeze_stem(self):
        """Freeze stem harus membuat parameter non-trainable."""
        backbone = build_backbone("resnet18", pretrained=False, freeze_stem=True)

        # Stem + layer1 harus frozen
        for param in backbone.stem.parameters():
            assert param.requires_grad is False
        for param in backbone.layer1.parameters():
            assert param.requires_grad is False

        # Layer2-4 harus trainable
        for param in backbone.layer2.parameters():
            assert param.requires_grad is True

    def test_no_freeze(self):
        """Tanpa freeze, semua parameter harus trainable."""
        backbone = build_backbone("resnet18", pretrained=False, freeze_stem=False)
        for param in backbone.parameters():
            assert param.requires_grad is True

    def test_get_out_channels(self):
        """get_out_channels harus mengembalikan channel yang benar."""
        backbone = build_backbone("resnet50", pretrained=False)
        channels = backbone.get_out_channels()
        assert len(channels) == 3
        assert channels == (512, 1024, 2048)

    def test_invalid_variant_raises(self):
        """Varian tidak valid harus raise ValueError."""
        with pytest.raises(ValueError):
            build_backbone("resnet999", pretrained=False)

    def test_supported_variants(self):
        """Semua varian yang didukung harus bisa dibuat."""
        for variant in ["resnet18", "resnet34", "resnet50", "resnet101"]:
            backbone = build_backbone(variant, pretrained=False)
            assert backbone.variant == variant

    def test_small_input(self):
        """Backbone harus bekerja dengan input 320x320."""
        backbone = build_backbone("resnet18", pretrained=False)
        x = torch.randn(1, 3, 320, 320)
        features = backbone(x)

        assert features[0].shape == (1, 128, 40, 40)
        assert features[1].shape == (1, 256, 20, 20)
        assert features[2].shape == (1, 512, 10, 10)


# ============================================================
# Tests — Neck
# ============================================================

class TestPANFPN:
    """Test PAN-FPN neck."""

    def test_output_shapes_resnet50(self):
        """Neck harus menghasilkan 3 fused features."""
        neck = build_neck(
            in_channels=(512, 1024, 2048),
            neck_channels=(256, 512, 1024),
        )
        features = [
            torch.randn(1, 512, 80, 80),
            torch.randn(1, 1024, 40, 40),
            torch.randn(1, 2048, 20, 20),
        ]
        outputs = neck(features)

        assert len(outputs) == 3
        assert outputs[0].shape == (1, 256, 80, 80)   # P3
        assert outputs[1].shape == (1, 512, 40, 40)   # N4
        assert outputs[2].shape == (1, 1024, 20, 20)  # N5

    def test_output_shapes_resnet18(self):
        """Neck harus bekerja dengan ResNet18 channels."""
        neck = build_neck(
            in_channels=(128, 256, 512),
            neck_channels=(128, 256, 512),
        )
        features = [
            torch.randn(1, 128, 80, 80),
            torch.randn(1, 256, 40, 40),
            torch.randn(1, 512, 20, 20),
        ]
        outputs = neck(features)

        assert outputs[0].shape == (1, 128, 80, 80)
        assert outputs[1].shape == (1, 256, 40, 40)
        assert outputs[2].shape == (1, 512, 20, 20)

    def test_get_out_channels(self):
        """get_out_channels harus mengembalikan neck channels."""
        neck_ch = (256, 512, 1024)
        neck = build_neck(
            in_channels=(512, 1024, 2048),
            neck_channels=neck_ch,
        )
        assert neck.get_out_channels() == neck_ch

    def test_batch_size(self):
        """Neck harus bekerja dengan berbagai batch size."""
        neck = build_neck(
            in_channels=(128, 256, 512),
            neck_channels=(128, 256, 512),
        )
        for bs in [1, 2, 4]:
            features = [
                torch.randn(bs, 128, 80, 80),
                torch.randn(bs, 256, 40, 40),
                torch.randn(bs, 512, 20, 20),
            ]
            outputs = neck(features)
            assert outputs[0].shape[0] == bs


# ============================================================
# Tests — Detection Head
# ============================================================

class TestDFL:
    """Test Distribution Focal Loss layer."""

    def test_output_shape(self):
        """DFL harus reduce 4*reg_max → 4."""
        dfl = DFL(reg_max=16)
        x = torch.randn(2, 64, 40, 40)  # 4 * 16 = 64
        out = dfl(x)
        assert out.shape == (2, 4, 40, 40)

    def test_weights_frozen(self):
        """DFL weights harus frozen (indices tetap)."""
        dfl = DFL(reg_max=16)
        assert dfl.conv.weight.requires_grad is False

    def test_weight_values(self):
        """DFL weights harus [0, 1, 2, ..., reg_max-1]."""
        reg_max = 8
        dfl = DFL(reg_max=reg_max)
        expected = torch.arange(reg_max, dtype=torch.float32)
        actual = dfl.conv.weight.data.view(-1)
        torch.testing.assert_close(actual, expected)


class TestDetectionHead:
    """Test Detection Head."""

    def test_output_format(self):
        """Head harus menghasilkan 3 tuple of lists."""
        head = build_head(
            num_classes=3,
            in_channels=(256, 512, 1024),
            reg_max=16,
        )
        features = [
            torch.randn(2, 256, 80, 80),
            torch.randn(2, 512, 40, 40),
            torch.randn(2, 1024, 20, 20),
        ]
        cls_scores, bbox_preds, raw_regs = head(features)

        assert len(cls_scores) == 3
        assert len(bbox_preds) == 3
        assert len(raw_regs) == 3

    def test_cls_output_shape(self):
        """Classification output harus (B, num_classes, H, W)."""
        head = build_head(num_classes=3, in_channels=(256, 512, 1024))
        features = [
            torch.randn(2, 256, 80, 80),
            torch.randn(2, 512, 40, 40),
            torch.randn(2, 1024, 20, 20),
        ]
        cls_scores, _, _ = head(features)

        assert cls_scores[0].shape == (2, 3, 80, 80)
        assert cls_scores[1].shape == (2, 3, 40, 40)
        assert cls_scores[2].shape == (2, 3, 20, 20)

    def test_bbox_output_shape(self):
        """Bbox decoded output harus (B, 4, H, W)."""
        head = build_head(num_classes=3, in_channels=(256, 512, 1024))
        features = [
            torch.randn(2, 256, 80, 80),
            torch.randn(2, 512, 40, 40),
            torch.randn(2, 1024, 20, 20),
        ]
        _, bbox_preds, _ = head(features)

        assert bbox_preds[0].shape == (2, 4, 80, 80)
        assert bbox_preds[1].shape == (2, 4, 40, 40)
        assert bbox_preds[2].shape == (2, 4, 20, 20)

    def test_raw_reg_output_shape(self):
        """Raw regression output harus (B, 4*reg_max, H, W)."""
        reg_max = 16
        head = build_head(num_classes=3, in_channels=(256, 512, 1024), reg_max=reg_max)
        features = [
            torch.randn(2, 256, 80, 80),
            torch.randn(2, 512, 40, 40),
            torch.randn(2, 1024, 20, 20),
        ]
        _, _, raw_regs = head(features)

        assert raw_regs[0].shape == (2, 64, 80, 80)  # 4 * 16
        assert raw_regs[1].shape == (2, 64, 40, 40)
        assert raw_regs[2].shape == (2, 64, 20, 20)


# ============================================================
# Tests — Full Model
# ============================================================

class TestYOLOv8ResNet:
    """Test full YOLOv8-ResNet model."""

    def test_forward_resnet18(self):
        """Forward pass ResNet18 harus berhasil."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        x = torch.randn(1, 3, 640, 640)
        cls_scores, bbox_preds, raw_regs = model(x)

        assert len(cls_scores) == 3
        assert cls_scores[0].shape[1] == 3  # num_classes

    def test_forward_resnet50(self):
        """Forward pass ResNet50 harus berhasil."""
        model = build_model("resnet50", num_classes=3, pretrained=False)
        x = torch.randn(1, 3, 640, 640)
        cls_scores, bbox_preds, raw_regs = model(x)

        assert len(cls_scores) == 3

    def test_output_grid_sizes(self):
        """Output grid sizes harus sesuai strides."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        x = torch.randn(1, 3, 640, 640)
        cls_scores, _, _ = model(x)

        # stride 8: 640/8 = 80
        assert cls_scores[0].shape[2] == 80
        assert cls_scores[0].shape[3] == 80
        # stride 16: 640/16 = 40
        assert cls_scores[1].shape[2] == 40
        # stride 32: 640/32 = 20
        assert cls_scores[2].shape[2] == 20

    def test_predict_returns_list(self):
        """predict() harus mengembalikan list per batch item."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        model.eval()
        x = torch.randn(2, 3, 640, 640)
        detections = model.predict(x)

        assert isinstance(detections, list)
        assert len(detections) == 2

    def test_predict_output_format(self):
        """Setiap detection harus format (N, 6)."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 640, 640)
        detections = model.predict(x)

        assert detections[0].ndim == 2
        if detections[0].shape[0] > 0:
            assert detections[0].shape[1] == 6  # x1, y1, x2, y2, score, cls

    def test_count_parameters(self):
        """count_parameters harus mengembalikan dict valid."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        params = model.count_parameters()

        assert "total" in params
        assert "trainable" in params
        assert "backbone_total" in params
        assert "neck_total" in params
        assert "head_total" in params
        assert params["total"] > 0
        assert params["total"] == (
            params["backbone_total"] + params["neck_total"] + params["head_total"]
        )

    def test_model_info(self):
        """model_info harus menghasilkan string non-empty."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        info = model.model_info()
        assert isinstance(info, str)
        assert "resnet18" in info

    def test_input_320(self):
        """Model harus bekerja dengan input 320x320."""
        model = build_model("resnet18", num_classes=3, img_size=320, pretrained=False)
        x = torch.randn(1, 3, 320, 320)
        cls_scores, _, _ = model(x)

        assert cls_scores[0].shape[2] == 40  # 320/8
        assert cls_scores[1].shape[2] == 20  # 320/16
        assert cls_scores[2].shape[2] == 10  # 320/32

    def test_batch_consistency(self):
        """Output batch dim harus konsisten."""
        model = build_model("resnet18", num_classes=3, pretrained=False)

        for bs in [1, 2, 4]:
            x = torch.randn(bs, 3, 640, 640)
            cls_scores, bbox_preds, _ = model(x)
            assert cls_scores[0].shape[0] == bs
            assert bbox_preds[0].shape[0] == bs


# ============================================================
# Tests — Loss
# ============================================================

class TestCIoULoss:
    """Test CIoU loss computation."""

    def test_perfect_overlap(self):
        """Box yang identik harus punya loss ≈ 0."""
        pred = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
        target = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
        loss = bbox_ciou_loss(pred, target)
        assert loss.item() < 0.01

    def test_no_overlap(self):
        """Box tanpa overlap harus punya loss > 1."""
        pred = torch.tensor([[0, 0, 10, 10]], dtype=torch.float32)
        target = torch.tensor([[100, 100, 110, 110]], dtype=torch.float32)
        loss = bbox_ciou_loss(pred, target)
        assert loss.item() > 1.0

    def test_partial_overlap(self):
        """Box dengan overlap partial harus punya loss antara 0 dan 2."""
        pred = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32)
        target = torch.tensor([[30, 30, 70, 70]], dtype=torch.float32)
        loss = bbox_ciou_loss(pred, target)
        assert 0.0 < loss.item() < 2.0

    def test_gradient_flow(self):
        """CIoU loss harus memungkinkan gradient flow."""
        pred = torch.tensor([[10, 10, 50, 50]], dtype=torch.float32, requires_grad=True)
        target = torch.tensor([[30, 30, 70, 70]], dtype=torch.float32)
        loss = bbox_ciou_loss(pred, target).sum()
        loss.backward()
        assert pred.grad is not None
        assert not torch.all(pred.grad == 0)

    def test_batch(self):
        """CIoU harus bekerja dengan multiple boxes."""
        pred = torch.tensor([
            [10, 10, 50, 50],
            [20, 20, 60, 60],
        ], dtype=torch.float32)
        target = torch.tensor([
            [10, 10, 50, 50],
            [30, 30, 70, 70],
        ], dtype=torch.float32)
        loss = bbox_ciou_loss(pred, target)
        assert loss.shape == (2,)


class TestDFLLoss:
    """Test Distribution Focal Loss."""

    def test_output_shape(self):
        """DFL loss harus (N,)."""
        pred = torch.randn(10, 16)
        target = torch.rand(10) * 14  # Continuous values 0-14
        loss = distribution_focal_loss(pred, target)
        assert loss.shape == (10,)

    def test_gradient_flow(self):
        """DFL loss harus memungkinkan gradient flow."""
        pred = torch.randn(5, 16, requires_grad=True)
        target = torch.rand(5) * 14
        loss = distribution_focal_loss(pred, target).mean()
        loss.backward()
        assert pred.grad is not None


class TestYOLOv8Loss:
    """Test YOLOv8 combined loss."""

    def test_loss_with_targets(self, dummy_targets):
        """Loss harus bisa dihitung dengan targets."""
        loss_fn = YOLOv8Loss(num_classes=3, reg_max=16)

        cls_scores = [
            torch.randn(2, 3, 80, 80, requires_grad=True),
            torch.randn(2, 3, 40, 40, requires_grad=True),
            torch.randn(2, 3, 20, 20, requires_grad=True),
        ]
        bbox_preds = [
            torch.randn(2, 4, 80, 80),
            torch.randn(2, 4, 40, 40),
            torch.randn(2, 4, 20, 20),
        ]
        raw_regs = [
            torch.randn(2, 64, 80, 80, requires_grad=True),
            torch.randn(2, 64, 40, 40, requires_grad=True),
            torch.randn(2, 64, 20, 20, requires_grad=True),
        ]

        total_loss, loss_dict = loss_fn(cls_scores, bbox_preds, raw_regs, dummy_targets)

        assert total_loss.item() > 0
        assert "box" in loss_dict
        assert "cls" in loss_dict
        assert "dfl" in loss_dict
        assert "total" in loss_dict

    def test_loss_without_targets(self):
        """Loss tanpa targets harus tetap bisa dihitung."""
        loss_fn = YOLOv8Loss(num_classes=3, reg_max=16)

        cls_scores = [torch.randn(2, 3, 80, 80)]
        bbox_preds = [torch.randn(2, 4, 80, 80)]
        raw_regs = [torch.randn(2, 64, 80, 80)]
        targets = torch.zeros((0, 6))

        total_loss, loss_dict = loss_fn(cls_scores, bbox_preds, raw_regs, targets)

        assert not torch.isnan(total_loss)

    def test_loss_backward(self, dummy_targets):
        """Loss harus memungkinkan backward pass."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        loss_fn = YOLOv8Loss(num_classes=3, reg_max=16)

        x = torch.randn(2, 3, 640, 640)
        cls_scores, bbox_preds, raw_regs = model(x)
        total_loss, _ = loss_fn(cls_scores, bbox_preds, raw_regs, dummy_targets)

        total_loss.backward()

        # Check gradients exist
        has_grad = False
        for param in model.parameters():
            if param.grad is not None and param.requires_grad:
                has_grad = True
                break
        assert has_grad, "Model harus punya gradients setelah backward"

    def test_loss_dict_values(self, dummy_targets):
        """Semua loss components harus finite."""
        loss_fn = YOLOv8Loss(num_classes=3, reg_max=16)

        cls_scores = [torch.randn(2, 3, 80, 80)]
        bbox_preds = [torch.randn(2, 4, 80, 80)]
        raw_regs = [torch.randn(2, 64, 80, 80)]

        _, loss_dict = loss_fn(cls_scores, bbox_preds, raw_regs, dummy_targets)

        for key, val in loss_dict.items():
            if key != "num_fg":
                assert torch.isfinite(val), f"Loss '{key}' harus finite, got {val}"


# ============================================================
# Tests — End-to-End
# ============================================================

class TestEndToEnd:
    """Test integrasi end-to-end: model + loss."""

    def test_training_step(self, dummy_targets):
        """Simulasi satu training step lengkap."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        loss_fn = YOLOv8Loss(num_classes=3, reg_max=16)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

        model.train()
        x = torch.randn(2, 3, 640, 640)

        # Forward
        cls_scores, bbox_preds, raw_regs = model(x)
        total_loss, loss_dict = loss_fn(cls_scores, bbox_preds, raw_regs, dummy_targets)

        # Backward
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        assert total_loss.item() > 0, "Loss harus positif"

    def test_inference_step(self):
        """Simulasi satu inference step."""
        model = build_model("resnet18", num_classes=3, pretrained=False)
        model.eval()

        x = torch.randn(1, 3, 640, 640)

        with torch.no_grad():
            detections = model.predict(x)

        assert isinstance(detections, list)
        assert len(detections) == 1

    def test_model_variants_forward(self):
        """Semua varian backbone harus bisa forward pass."""
        for variant in ["resnet18", "resnet34", "resnet50", "resnet101"]:
            model = build_model(variant, num_classes=3, pretrained=False)
            x = torch.randn(1, 3, 640, 640)
            cls_scores, bbox_preds, raw_regs = model(x)

            assert len(cls_scores) == 3, f"Failed for {variant}"
            assert cls_scores[0].shape[1] == 3, f"Failed for {variant}"


# ============================================================
# Runner
# ============================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
