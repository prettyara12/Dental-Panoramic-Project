# ============================================================
# model/backbone/resnet.py
# Custom ResNet backbone untuk YOLOv8.
# Mengekstrak multi-scale feature maps (C3, C4, C5)
# dari ResNet pretrained (ImageNet) torchvision.
# ============================================================

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional

import torchvision.models as models

from model.blocks import ConvBnAct


# Channel output per layer untuk setiap varian ResNet
# layer2 (C3, stride 8), layer3 (C4, stride 16), layer4 (C5, stride 32)
RESNET_CHANNELS: Dict[str, Tuple[int, int, int]] = {
    "resnet18":  (128, 256, 512),
    "resnet34":  (128, 256, 512),
    "resnet50":  (512, 1024, 2048),
    "resnet101": (512, 1024, 2048),
}


class ResNetBackbone(nn.Module):
    """
    ResNet backbone untuk object detection.

    Menggunakan ResNet pretrained dari torchvision dan mengekstrak
    feature maps pada 3 level skala berbeda:
    - C3 (stride 8):  layer2 output — detail halus (small objects)
    - C4 (stride 16): layer3 output — skala menengah
    - C5 (stride 32): layer4 output — semantic kuat (large objects)

    Feature maps ini kemudian diteruskan ke neck (PAN-FPN)
    untuk feature fusion multi-scale.

    Args:
        variant: Varian ResNet ("resnet18", "resnet34", "resnet50", "resnet101").
        pretrained: Gunakan weights pretrained ImageNet.
        out_channels: Jumlah channel output setelah adapter.
                      List 3 nilai [c3_out, c4_out, c5_out].
                      Jika None, gunakan channel asli ResNet.
        freeze_stem: Freeze stem (conv1 + bn1 + layer1) — fitur dasar
                     yang sudah cukup baik dari pretrained.
    """

    SUPPORTED_VARIANTS = list(RESNET_CHANNELS.keys())

    def __init__(
        self,
        variant: str = "resnet50",
        pretrained: bool = True,
        out_channels: Optional[List[int]] = None,
        freeze_stem: bool = True,
    ):
        super().__init__()

        if variant not in self.SUPPORTED_VARIANTS:
            raise ValueError(
                f"Varian '{variant}' tidak didukung. "
                f"Pilih dari: {self.SUPPORTED_VARIANTS}"
            )

        self.variant = variant
        self.native_channels = RESNET_CHANNELS[variant]

        # Load pretrained ResNet
        resnet = self._load_resnet(variant, pretrained)

        # Stem: conv1 → bn1 → relu → maxpool (stride 4)
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
        )

        # Feature extraction layers
        self.layer1 = resnet.layer1   # stride 4  (bagian stem, bukan output)
        self.layer2 = resnet.layer2   # stride 8  → C3
        self.layer3 = resnet.layer3   # stride 16 → C4
        self.layer4 = resnet.layer4   # stride 32 → C5

        # Channel adapters: menyesuaikan channel output ke yang diharapkan neck
        if out_channels is not None:
            assert len(out_channels) == 3, "out_channels harus list 3 nilai"
            self.adapters = nn.ModuleList([
                ConvBnAct(self.native_channels[i], out_channels[i], kernel_size=1)
                if self.native_channels[i] != out_channels[i]
                else nn.Identity()
                for i in range(3)
            ])
            self.out_channels = tuple(out_channels)
        else:
            self.adapters = nn.ModuleList([nn.Identity()] * 3)
            self.out_channels = self.native_channels

        # Freeze stem layers (conv1, bn1, layer1)
        if freeze_stem:
            self._freeze_stem()

    @staticmethod
    def _load_resnet(variant: str, pretrained: bool) -> nn.Module:
        """Load ResNet dari torchvision dengan atau tanpa pretrained weights."""
        weights = "IMAGENET1K_V1" if pretrained else None

        factory = {
            "resnet18":  models.resnet18,
            "resnet34":  models.resnet34,
            "resnet50":  models.resnet50,
            "resnet101": models.resnet101,
        }

        return factory[variant](weights=weights)

    def _freeze_stem(self):
        """Freeze stem dan layer1 — tidak perlu fine-tune fitur level rendah."""
        for module in [self.stem, self.layer1]:
            for param in module.parameters():
                param.requires_grad = False

    def get_out_channels(self) -> Tuple[int, int, int]:
        """Kembalikan jumlah channel output per level."""
        return self.out_channels

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass: ekstrak multi-scale features.

        Args:
            x: Input tensor (B, 3, H, W).

        Returns:
            List of 3 feature maps:
            - C3: (B, c3, H/8,  W/8)
            - C4: (B, c4, H/16, W/16)
            - C5: (B, c5, H/32, W/32)
        """
        # Stem + Layer1 (stride 4)
        x = self.stem(x)
        x = self.layer1(x)

        # Multi-scale feature extraction
        c3 = self.layer2(x)     # stride 8
        c4 = self.layer3(c3)    # stride 16
        c5 = self.layer4(c4)    # stride 32

        # Apply channel adapters
        c3 = self.adapters[0](c3)
        c4 = self.adapters[1](c4)
        c5 = self.adapters[2](c5)

        return [c3, c4, c5]


def build_backbone(
    variant: str = "resnet50",
    pretrained: bool = True,
    out_channels: Optional[List[int]] = None,
    freeze_stem: bool = True,
) -> ResNetBackbone:
    """
    Factory function untuk membuat ResNet backbone.

    Args:
        variant: "resnet18", "resnet34", "resnet50", atau "resnet101".
        pretrained: Gunakan ImageNet pretrained weights.
        out_channels: Channel output kustom [c3, c4, c5].
        freeze_stem: Freeze layer awal.

    Returns:
        Instance ResNetBackbone.
    """
    return ResNetBackbone(
        variant=variant,
        pretrained=pretrained,
        out_channels=out_channels,
        freeze_stem=freeze_stem,
    )


if __name__ == "__main__":
    print("=== Test ResNet Backbone ===\n")

    dummy_input = torch.randn(1, 3, 640, 640)

    for variant in ["resnet18", "resnet50"]:
        backbone = build_backbone(variant=variant, pretrained=False)
        features = backbone(dummy_input)

        print(f"{variant}:")
        for i, f in enumerate(features):
            print(f"  C{i+3}: {f.shape} (channels={f.shape[1]})")

        # Count parameters
        total = sum(p.numel() for p in backbone.parameters())
        trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
        print(f"  Parameters: {total:,} total, {trainable:,} trainable")
        print()

    print("Backbone berhasil!")
