# ============================================================
# model/yolov8_resnet.py
# Full model: Backbone (ResNet) + Neck (PAN-FPN) + Head (Detect)
# Menggabungkan semua komponen menjadi satu nn.Module.
# ============================================================

import torch
import torch.nn as nn
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

from model.backbone.resnet import ResNetBackbone, build_backbone
from model.neck.pan_fpn import PANFPN, build_neck
from model.head.detect_head import DetectionHead, build_head


class YOLOv8ResNet(nn.Module):
    """
    YOLOv8 dengan custom ResNet backbone.

    Arsitektur end-to-end:
        Input → ResNet Backbone → PAN-FPN Neck → Detection Head → Output

    Output format (training):
        - cls_scores: List of (B, num_classes, Hi, Wi) per skala
        - bbox_preds: List of (B, 4, Hi, Wi) per skala — decoded ltrb
        - raw_regs:   List of (B, 4*reg_max, Hi, Wi) per skala — untuk DFL loss

    Output format (inference):
        - detections: (B, N, 4 + 1 + 1) — [x1, y1, x2, y2, score, class_id]
          setelah postprocessing + NMS

    Args:
        backbone_name: Varian ResNet ("resnet18", "resnet34", "resnet50", "resnet101").
        num_classes: Jumlah kelas deteksi (default 3).
        img_size: Ukuran input citra (default 640).
        pretrained: Gunakan backbone pretrained ImageNet.
        reg_max: Jumlah bins DFL (default 16).
        neck_channels: Channel neck. None = auto berdasarkan backbone.
        conf_threshold: Confidence threshold untuk inference.
        nms_threshold: IoU threshold untuk NMS.
    """

    # Default neck channels per backbone family
    DEFAULT_NECK_CHANNELS = {
        "resnet18":  (128, 256, 512),
        "resnet34":  (128, 256, 512),
        "resnet50":  (256, 512, 1024),
        "resnet101": (256, 512, 1024),
    }

    def __init__(
        self,
        backbone_name: str = "resnet50",
        num_classes: int = 3,
        img_size: int = 640,
        pretrained: bool = True,
        reg_max: int = 16,
        neck_channels: Optional[Tuple[int, int, int]] = None,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.reg_max = reg_max
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        # Tentukan neck channels
        if neck_channels is None:
            neck_channels = self.DEFAULT_NECK_CHANNELS[backbone_name]

        # ===== Backbone =====
        self.backbone = build_backbone(
            variant=backbone_name,
            pretrained=pretrained,
            out_channels=list(neck_channels),
            freeze_stem=pretrained,
        )

        # ===== Neck =====
        backbone_out = self.backbone.get_out_channels()
        self.neck = build_neck(
            in_channels=backbone_out,
            neck_channels=neck_channels,
        )

        # ===== Head =====
        neck_out = self.neck.get_out_channels()
        self.head = build_head(
            num_classes=num_classes,
            in_channels=neck_out,
            reg_max=reg_max,
        )

        # Strides per detection level
        self.strides = [8, 16, 32]

        # Grid cache (dibuat saat forward pertama kali)
        self._grid_cache: Dict[str, torch.Tensor] = {}

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Forward pass (training mode).

        Args:
            x: Input tensor (B, 3, H, W).

        Returns:
            Tuple (cls_scores, bbox_preds, raw_regs):
            - cls_scores: List[(B, num_classes, Hi, Wi)] per skala
            - bbox_preds: List[(B, 4, Hi, Wi)] decoded ltrb offsets
            - raw_regs:   List[(B, 4*reg_max, Hi, Wi)] raw distribution
        """
        # Backbone → multi-scale features
        features = self.backbone(x)

        # Neck → fused features
        fused = self.neck(features)

        # Head → predictions
        cls_scores, bbox_preds, raw_regs = self.head(fused)

        return cls_scores, bbox_preds, raw_regs

    def _make_grid(
        self, h: int, w: int, stride: int, device: torch.device
    ) -> torch.Tensor:
        """
        Buat grid koordinat anchor points untuk satu skala.

        Args:
            h: Tinggi feature map.
            w: Lebar feature map.
            stride: Stride skala.
            device: Device tensor.

        Returns:
            grid: (h*w, 2) — koordinat (x, y) center setiap cell dalam piksel.
        """
        cache_key = f"{h}_{w}_{stride}"
        if cache_key in self._grid_cache:
            cached = self._grid_cache[cache_key]
            if cached.device == device:
                return cached

        # Buat grid: setiap cell center = (col + 0.5, row + 0.5) * stride
        yv, xv = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij",
        )
        grid = torch.stack([xv, yv], dim=-1).reshape(-1, 2)
        grid = (grid + 0.5) * stride

        self._grid_cache[cache_key] = grid
        return grid

    def _ltrb_to_xyxy(
        self, ltrb: torch.Tensor, anchor_points: torch.Tensor, stride: int
    ) -> torch.Tensor:
        """
        Konversi prediksi ltrb (left, top, right, bottom) ke xyxy format.

        ltrb menyatakan jarak dari anchor point ke keempat sisi bbox.

        Args:
            ltrb: (N, 4) — distances [left, top, right, bottom] dalam unit grid.
            anchor_points: (N, 2) — koordinat anchor (x, y) dalam piksel.
            stride: Stride skala (untuk scaling ltrb).

        Returns:
            xyxy: (N, 4) — bounding box [x1, y1, x2, y2] dalam piksel.
        """
        # Scale ltrb ke piksel
        ltrb = ltrb * stride

        x1 = anchor_points[:, 0] - ltrb[:, 0]
        y1 = anchor_points[:, 1] - ltrb[:, 1]
        x2 = anchor_points[:, 0] + ltrb[:, 2]
        y2 = anchor_points[:, 1] + ltrb[:, 3]

        return torch.stack([x1, y1, x2, y2], dim=-1)

    @torch.no_grad()
    def postprocess(
        self,
        cls_scores: List[torch.Tensor],
        bbox_preds: List[torch.Tensor],
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
        max_detections: int = 300,
    ) -> List[torch.Tensor]:
        """
        Postprocessing: decode prediksi → NMS → deteksi final.

        Args:
            cls_scores: List[(B, num_classes, Hi, Wi)] dari head.
            bbox_preds: List[(B, 4, Hi, Wi)] decoded ltrb dari head.
            conf_threshold: Threshold confidence (default self.conf_threshold).
            nms_threshold: Threshold NMS IoU (default self.nms_threshold).
            max_detections: Maks deteksi per citra.

        Returns:
            List of tensors per batch:
            - (N, 6): [x1, y1, x2, y2, confidence, class_id]
            Koordinat dalam piksel (relatif terhadap input img_size).
        """
        if conf_threshold is None:
            conf_threshold = self.conf_threshold
        if nms_threshold is None:
            nms_threshold = self.nms_threshold

        device = cls_scores[0].device
        batch_size = cls_scores[0].shape[0]

        # Kumpulkan prediksi dari semua skala
        all_boxes = []
        all_scores = []

        for i, (cls, bbox) in enumerate(zip(cls_scores, bbox_preds)):
            b, nc, h, w = cls.shape
            stride = self.strides[i]

            # Grid anchor points
            anchor_points = self._make_grid(h, w, stride, device)  # (h*w, 2)

            # Reshape predictions
            cls_flat = cls.sigmoid().permute(0, 2, 3, 1).reshape(b, -1, nc)  # (B, h*w, nc)
            bbox_flat = bbox.permute(0, 2, 3, 1).reshape(b, -1, 4)  # (B, h*w, 4)

            # Decode ltrb → xyxy
            for bi in range(b):
                boxes_xyxy = self._ltrb_to_xyxy(
                    bbox_flat[bi], anchor_points, stride
                )  # (h*w, 4)

                if len(all_boxes) <= bi:
                    all_boxes.append([])
                    all_scores.append([])

                all_boxes[bi].append(boxes_xyxy)
                all_scores[bi].append(cls_flat[bi])

        # NMS per batch item
        results = []
        for bi in range(batch_size):
            boxes = torch.cat(all_boxes[bi], dim=0)    # (total_cells, 4)
            scores = torch.cat(all_scores[bi], dim=0)   # (total_cells, nc)

            # Max class score per box
            max_scores, class_ids = scores.max(dim=1)   # (total_cells,)

            # Filter by confidence
            mask = max_scores > conf_threshold
            boxes = boxes[mask]
            max_scores = max_scores[mask]
            class_ids = class_ids[mask]

            if len(boxes) == 0:
                results.append(torch.zeros((0, 6), device=device))
                continue

            # Clip boxes ke image boundary
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, self.img_size)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, self.img_size)

            # Per-class NMS
            # Offset boxes per class agar NMS bekerja per-class
            offset = class_ids.float() * self.img_size
            boxes_for_nms = boxes.clone()
            boxes_for_nms[:, 0] += offset
            boxes_for_nms[:, 1] += offset
            boxes_for_nms[:, 2] += offset
            boxes_for_nms[:, 3] += offset

            keep = torch.ops.torchvision.nms(
                boxes_for_nms, max_scores, nms_threshold
            )

            # Limit detections
            if len(keep) > max_detections:
                keep = keep[:max_detections]

            det = torch.cat([
                boxes[keep],
                max_scores[keep].unsqueeze(1),
                class_ids[keep].float().unsqueeze(1),
            ], dim=1)  # (N, 6)

            results.append(det)

        return results

    def predict(
        self,
        x: torch.Tensor,
        conf_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
    ) -> List[torch.Tensor]:
        """
        Inference: forward + postprocess.

        Args:
            x: Input tensor (B, 3, H, W).
            conf_threshold: Confidence threshold.
            nms_threshold: NMS IoU threshold.

        Returns:
            List of (N, 6): [x1, y1, x2, y2, score, class_id] per batch item.
        """
        cls_scores, bbox_preds, _ = self.forward(x)
        return self.postprocess(
            cls_scores, bbox_preds,
            conf_threshold=conf_threshold,
            nms_threshold=nms_threshold,
        )

    def count_parameters(self) -> Dict[str, int]:
        """Hitung jumlah parameter per komponen."""
        def _count(module):
            return sum(p.numel() for p in module.parameters())

        def _count_trainable(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        return {
            "backbone_total": _count(self.backbone),
            "backbone_trainable": _count_trainable(self.backbone),
            "neck_total": _count(self.neck),
            "neck_trainable": _count_trainable(self.neck),
            "head_total": _count(self.head),
            "head_trainable": _count_trainable(self.head),
            "total": _count(self),
            "trainable": _count_trainable(self),
        }

    def model_info(self) -> str:
        """Informasi lengkap model."""
        params = self.count_parameters()
        info = [
            f"YOLOv8-ResNet Model Info",
            f"  Backbone:  {self.backbone.variant}",
            f"  Classes:   {self.num_classes}",
            f"  Img size:  {self.img_size}",
            f"  Reg max:   {self.reg_max}",
            f"  Strides:   {self.strides}",
            f"  Parameters:",
            f"    Backbone:  {params['backbone_total']:>12,} ({params['backbone_trainable']:,} trainable)",
            f"    Neck:      {params['neck_total']:>12,} ({params['neck_trainable']:,} trainable)",
            f"    Head:      {params['head_total']:>12,} ({params['head_trainable']:,} trainable)",
            f"    Total:     {params['total']:>12,} ({params['trainable']:,} trainable)",
        ]
        return "\n".join(info)


def build_model(
    backbone_name: str = "resnet50",
    num_classes: int = 3,
    img_size: int = 640,
    pretrained: bool = True,
    reg_max: int = 16,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
) -> YOLOv8ResNet:
    """
    Factory function untuk membuat YOLOv8-ResNet model.

    Args:
        backbone_name: Varian ResNet.
        num_classes: Jumlah kelas.
        img_size: Ukuran input.
        pretrained: Gunakan pretrained backbone.
        reg_max: Bins DFL.
        conf_threshold: Threshold confidence.
        nms_threshold: Threshold NMS.

    Returns:
        Instance YOLOv8ResNet.
    """
    return YOLOv8ResNet(
        backbone_name=backbone_name,
        num_classes=num_classes,
        img_size=img_size,
        pretrained=pretrained,
        reg_max=reg_max,
        conf_threshold=conf_threshold,
        nms_threshold=nms_threshold,
    )


def build_model_from_config(config_path: str) -> YOLOv8ResNet:
    """
    Bangun model dari file konfigurasi YAML.

    Args:
        config_path: Path ke file YAML konfigurasi model.

    Returns:
        Instance YOLOv8ResNet.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return build_model(
        backbone_name=config.get("backbone", "resnet50"),
        num_classes=config.get("num_classes", 3),
        img_size=config.get("img_size", 640),
        pretrained=config.get("pretrained", True),
        reg_max=config.get("reg_max", 16),
        conf_threshold=config.get("conf_threshold", 0.25),
        nms_threshold=config.get("nms_threshold", 0.45),
    )


if __name__ == "__main__":
    print("=== Test YOLOv8-ResNet Full Model ===\n")

    model = build_model(
        backbone_name="resnet50",
        num_classes=3,
        pretrained=False,
    )

    print(model.model_info())

    # Test forward (training)
    dummy = torch.randn(2, 3, 640, 640)
    cls_scores, bbox_preds, raw_regs = model(dummy)

    print("\nForward pass (training):")
    for i, (cls, bbox, reg) in enumerate(zip(cls_scores, bbox_preds, raw_regs)):
        level = ["P3", "N4", "N5"][i]
        print(f"  {level}: cls={cls.shape}, bbox={bbox.shape}, reg={reg.shape}")

    # Test inference
    model.eval()
    detections = model.predict(dummy)
    print(f"\nInference:")
    for i, det in enumerate(detections):
        print(f"  Batch {i}: {det.shape[0]} detections, shape={det.shape}")

    print("\nModel berhasil!")
