# ============================================================
# model/neck/pan_fpn.py
# PAN-FPN (Path Aggregation Network + Feature Pyramid Network)
# Neck untuk feature fusion multi-scale.
# ============================================================

import torch
import torch.nn as nn
from typing import List, Tuple

from model.blocks import ConvBnAct, C2f, SPPF


class PANFPN(nn.Module):
    """
    PAN-FPN Neck untuk YOLOv8 dengan custom backbone.

    Menerima 3 level feature maps dari backbone (C3, C4, C5)
    dan melakukan feature fusion multi-scale:

    1. SPPF pada C5 — memperluas receptive field
    2. Top-down pathway (FPN):
       - C5' → upsample → concat(C4) → C2f → P4
       - P4  → upsample → concat(C3) → C2f → P3
    3. Bottom-up pathway (PAN):
       - P3 → downsample → concat(P4) → C2f → N4
       - N4 → downsample → concat(C5') → C2f → N5

    Output: [P3, N4, N5] — 3 skala feature untuk detection head.

    Args:
        in_channels: Channel input dari backbone [c3, c4, c5].
        neck_channels: Channel intermediary neck [n3, n4, n5].
        num_c2f_blocks: Jumlah bottleneck di setiap C2f (default 1).
    """

    def __init__(
        self,
        in_channels: Tuple[int, int, int] = (256, 512, 1024),
        neck_channels: Tuple[int, int, int] = (256, 512, 1024),
        num_c2f_blocks: int = 1,
    ):
        super().__init__()
        c3_in, c4_in, c5_in = in_channels
        n3, n4, n5 = neck_channels

        # ===== SPPF pada C5 =====
        self.sppf = SPPF(c5_in, n5)

        # ===== Top-down pathway (FPN) =====

        # C5' → lateral conv untuk reduce channels sebelum upsample
        self.lateral_c5 = ConvBnAct(n5, n4, kernel_size=1)
        self.upsample1 = nn.Upsample(scale_factor=2, mode="nearest")
        # Concat(upsample(C5'), C4) → C2f → P4
        self.fpn_c2f_p4 = C2f(
            n4 + c4_in, n4, n=num_c2f_blocks, shortcut=False
        )

        self.lateral_p4 = ConvBnAct(n4, n3, kernel_size=1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode="nearest")
        # Concat(upsample(P4), C3) → C2f → P3
        self.fpn_c2f_p3 = C2f(
            n3 + c3_in, n3, n=num_c2f_blocks, shortcut=False
        )

        # ===== Bottom-up pathway (PAN) =====

        # P3 → downsample → concat(P4) → C2f → N4
        self.downsample1 = ConvBnAct(n3, n3, kernel_size=3, stride=2)
        self.pan_c2f_n4 = C2f(
            n3 + n4, n4, n=num_c2f_blocks, shortcut=False
        )

        # N4 → downsample → concat(C5') → C2f → N5
        self.downsample2 = ConvBnAct(n4, n4, kernel_size=3, stride=2)
        self.pan_c2f_n5 = C2f(
            n4 + n5, n5, n=num_c2f_blocks, shortcut=False
        )

        # Store output channels
        self.out_channels = neck_channels

    def get_out_channels(self) -> Tuple[int, int, int]:
        """Kembalikan channel output per level."""
        return self.out_channels

    def forward(
        self, features: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """
        Forward pass PAN-FPN.

        Args:
            features: [C3, C4, C5] dari backbone.
                - C3: (B, c3, H/8,  W/8)
                - C4: (B, c4, H/16, W/16)
                - C5: (B, c5, H/32, W/32)

        Returns:
            [P3, N4, N5] fused features.
                - P3: (B, n3, H/8,  W/8)   — small objects
                - N4: (B, n4, H/16, W/16)  — medium objects
                - N5: (B, n5, H/32, W/32)  — large objects
        """
        c3, c4, c5 = features

        # ===== SPPF =====
        c5_sppf = self.sppf(c5)  # (B, n5, H/32, W/32)

        # ===== Top-down (FPN) =====
        # C5' → lateral → upsample → concat with C4
        p5_up = self.upsample1(self.lateral_c5(c5_sppf))  # (B, n4, H/16, W/16)
        p4 = self.fpn_c2f_p4(torch.cat([p5_up, c4], dim=1))  # (B, n4, H/16, W/16)

        # P4 → lateral → upsample → concat with C3
        p4_up = self.upsample2(self.lateral_p4(p4))  # (B, n3, H/8, W/8)
        p3 = self.fpn_c2f_p3(torch.cat([p4_up, c3], dim=1))  # (B, n3, H/8, W/8)

        # ===== Bottom-up (PAN) =====
        # P3 → downsample → concat with P4
        p3_down = self.downsample1(p3)  # (B, n3, H/16, W/16)
        n4 = self.pan_c2f_n4(torch.cat([p3_down, p4], dim=1))  # (B, n4, H/16, W/16)

        # N4 → downsample → concat with C5'
        n4_down = self.downsample2(n4)  # (B, n4, H/32, W/32)
        n5 = self.pan_c2f_n5(torch.cat([n4_down, c5_sppf], dim=1))  # (B, n5, H/32, W/32)

        return [p3, n4, n5]


def build_neck(
    in_channels: Tuple[int, int, int],
    neck_channels: Tuple[int, int, int] = (256, 512, 1024),
    num_c2f_blocks: int = 1,
) -> PANFPN:
    """
    Factory function untuk membuat PAN-FPN neck.

    Args:
        in_channels: Channel input dari backbone [c3, c4, c5].
        neck_channels: Channel intermediary [n3, n4, n5].
        num_c2f_blocks: Jumlah bottleneck blocks per C2f.

    Returns:
        Instance PANFPN.
    """
    return PANFPN(
        in_channels=in_channels,
        neck_channels=neck_channels,
        num_c2f_blocks=num_c2f_blocks,
    )


if __name__ == "__main__":
    print("=== Test PAN-FPN Neck ===\n")

    # Simulasikan output backbone ResNet50
    c3 = torch.randn(1, 512, 80, 80)    # stride 8
    c4 = torch.randn(1, 1024, 40, 40)   # stride 16
    c5 = torch.randn(1, 2048, 20, 20)   # stride 32

    neck = build_neck(
        in_channels=(512, 1024, 2048),
        neck_channels=(256, 512, 1024),
    )

    outputs = neck([c3, c4, c5])

    print("Input (dari backbone):")
    print(f"  C3: {c3.shape}")
    print(f"  C4: {c4.shape}")
    print(f"  C5: {c5.shape}")

    print("\nOutput (ke head):")
    for i, out in enumerate(outputs):
        level = ["P3", "N4", "N5"][i]
        print(f"  {level}: {out.shape}")

    total = sum(p.numel() for p in neck.parameters())
    print(f"\nParameters: {total:,}")
    print("PAN-FPN berhasil!")
