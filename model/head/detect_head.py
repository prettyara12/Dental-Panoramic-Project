# ============================================================
# model/head/detect_head.py
# YOLOv8-style Anchor-Free Detection Head dengan DFL.
# Decoupled head: branch terpisah untuk klasifikasi dan regresi.
# ============================================================

import math
import torch
import torch.nn as nn
from typing import List, Tuple

from model.blocks import ConvBnAct


class DFL(nn.Module):
    """
    Distribution Focal Loss layer.

    Mengkonversi distribusi prediksi bbox menjadi nilai integral.
    Digunakan di YOLOv8 untuk regresi bbox yang lebih akurat:
    alih-alih memprediksi 4 offset langsung, model memprediksi
    distribusi probabilitas atas reg_max bins, lalu mengambil
    ekspektasi (integral) sebagai output.

    Args:
        reg_max: Jumlah bins distribusi (default 16).
    """

    def __init__(self, reg_max: int = 16):
        super().__init__()
        self.reg_max = reg_max

        # Konvolusi 1x1 untuk komputasi integral (dot product dengan indices)
        self.conv = nn.Conv2d(reg_max, 1, kernel_size=1, bias=False)
        # Weight tetap: [0, 1, 2, ..., reg_max-1]
        nn.init.constant_(self.conv.weight, 0)
        indices = torch.arange(reg_max, dtype=torch.float32)
        self.conv.weight.data = indices.view(1, reg_max, 1, 1)
        self.conv.weight.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 4 * reg_max, H, W) — distribusi prediksi per sisi bbox.

        Returns:
            (B, 4, H, W) — decoded bbox offsets (ltrb: left, top, right, bottom).
        """
        b, _, h, w = x.shape
        # Reshape ke (B, 4, reg_max, H, W)
        x = x.view(b, 4, self.reg_max, h, w)
        # Softmax per distribusi
        x = x.softmax(dim=2)
        # Reshape untuk conv: (B*4, reg_max, H, W)
        x = x.view(b * 4, self.reg_max, h, w)
        # Integral: dot product dengan indices → (B*4, 1, H, W)
        x = self.conv(x)
        # Reshape kembali: (B, 4, H, W)
        x = x.view(b, 4, h, w)
        return x


class DetectionHead(nn.Module):
    """
    YOLOv8 Anchor-Free Detection Head (Decoupled).

    Arsitektur per skala:
    - Classification branch: ConvBnAct → ConvBnAct → Conv2d(num_classes)
    - Regression branch:     ConvBnAct → ConvBnAct → Conv2d(4 * reg_max)

    Output prediksi untuk setiap grid cell berisi:
    - 4 * reg_max nilai untuk distribusi bbox (didecode oleh DFL)
    - num_classes nilai confidence per kelas

    Args:
        num_classes: Jumlah kelas deteksi.
        in_channels: Channel input per skala [p3, p4, p5].
        reg_max: Jumlah bins DFL (default 16).
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_channels: Tuple[int, ...] = (256, 512, 1024),
        reg_max: int = 16,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.num_levels = len(in_channels)

        # DFL layer (shared)
        self.dfl = DFL(reg_max=reg_max)

        # Head per skala — decoupled classification + regression
        self.cls_heads = nn.ModuleList()
        self.reg_heads = nn.ModuleList()

        for ch in in_channels:
            # Pilih hidden channels: minimal 64, atau ch // 4 jika ch besar
            hidden = max(64, ch // 4)

            # Classification branch
            self.cls_heads.append(nn.Sequential(
                ConvBnAct(ch, hidden, kernel_size=3),
                ConvBnAct(hidden, hidden, kernel_size=3),
                nn.Conv2d(hidden, num_classes, kernel_size=1),
            ))

            # Regression branch
            self.reg_heads.append(nn.Sequential(
                ConvBnAct(ch, hidden, kernel_size=3),
                ConvBnAct(hidden, hidden, kernel_size=3),
                nn.Conv2d(hidden, 4 * reg_max, kernel_size=1),
            ))

        self._initialize_biases()

    def _initialize_biases(self):
        """
        Inisialisasi bias classification head.

        Prior probability rendah (~0.01) agar training stabil di awal
        (kebanyakan grid cell bukan objek).
        """
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)

        for cls_head in self.cls_heads:
            # Layer terakhir di sequential adalah Conv2d
            last_conv = cls_head[-1]
            nn.init.constant_(last_conv.bias, bias_value)

    def forward(
        self, features: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Forward pass detection head.

        Args:
            features: [P3, N4, N5] dari neck.

        Returns:
            Tuple berisi 3 list (per skala):
            - cls_scores: List[(B, num_classes, Hi, Wi)] — raw logits
            - bbox_preds: List[(B, 4, Hi, Wi)] — decoded bbox offsets (ltrb)
            - raw_reg:    List[(B, 4*reg_max, Hi, Wi)] — raw regression (untuk loss DFL)
        """
        cls_scores = []
        bbox_preds = []
        raw_reg_list = []

        for i, feat in enumerate(features):
            # Classification
            cls = self.cls_heads[i](feat)  # (B, num_classes, H, W)
            cls_scores.append(cls)

            # Regression
            reg = self.reg_heads[i](feat)  # (B, 4*reg_max, H, W)
            raw_reg_list.append(reg)

            # Decode via DFL
            bbox = self.dfl(reg)  # (B, 4, H, W)
            bbox_preds.append(bbox)

        return cls_scores, bbox_preds, raw_reg_list


def build_head(
    num_classes: int = 3,
    in_channels: Tuple[int, ...] = (256, 512, 1024),
    reg_max: int = 16,
) -> DetectionHead:
    """
    Factory function untuk membuat detection head.

    Args:
        num_classes: Jumlah kelas.
        in_channels: Channel input per skala dari neck.
        reg_max: Jumlah bins DFL.

    Returns:
        Instance DetectionHead.
    """
    return DetectionHead(
        num_classes=num_classes,
        in_channels=in_channels,
        reg_max=reg_max,
    )


if __name__ == "__main__":
    print("=== Test Detection Head ===\n")

    # Simulasikan output neck
    p3 = torch.randn(2, 256, 80, 80)
    n4 = torch.randn(2, 512, 40, 40)
    n5 = torch.randn(2, 1024, 20, 20)

    head = build_head(
        num_classes=3,
        in_channels=(256, 512, 1024),
        reg_max=16,
    )

    cls_scores, bbox_preds, raw_regs = head([p3, n4, n5])

    print("Output per skala:")
    for i, (cls, bbox, reg) in enumerate(zip(cls_scores, bbox_preds, raw_regs)):
        level = ["P3 (80×80)", "N4 (40×40)", "N5 (20×20)"][i]
        print(f"  {level}:")
        print(f"    cls:  {cls.shape}")
        print(f"    bbox: {bbox.shape}")
        print(f"    reg:  {reg.shape}")

    total = sum(p.numel() for p in head.parameters())
    print(f"\nParameters: {total:,}")
    print("Detection Head berhasil!")
