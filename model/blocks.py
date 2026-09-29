# ============================================================
# model/blocks.py
# Building blocks dasar untuk arsitektur YOLOv8.
# Digunakan oleh backbone adapter, neck (PAN-FPN), dan head.
# ============================================================

import torch
import torch.nn as nn
from typing import List, Optional


class ConvBnAct(nn.Module):
    """
    Modul dasar YOLOv8: Conv2d + BatchNorm2d + Activation.

    Menggabungkan tiga operasi yang hampir selalu muncul bersama
    di arsitektur deteksi objek modern.

    Args:
        in_channels: Jumlah channel input.
        out_channels: Jumlah channel output.
        kernel_size: Ukuran kernel konvolusi.
        stride: Stride konvolusi.
        padding: Padding konvolusi. None = auto (kernel_size // 2).
        groups: Groups untuk depthwise conv.
        act: Aktivasi. True=SiLU, False=Identity, atau nn.Module kustom.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        stride: int = 1,
        padding: Optional[int] = None,
        groups: int = 1,
        act: bool = True,
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,  # Tidak perlu bias karena ada BatchNorm
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """
    Bottleneck block standar dengan residual connection.

    Struktur: x → Conv1x1 → Conv3x3 → + shortcut → output

    Args:
        in_channels: Jumlah channel input.
        out_channels: Jumlah channel output.
        shortcut: Gunakan residual connection (True/False).
        expansion: Rasio ekspansi hidden channels (default 0.5).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        shortcut: bool = True,
        expansion: float = 0.5,
    ):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConvBnAct(in_channels, hidden_channels, kernel_size=3)
        self.cv2 = ConvBnAct(hidden_channels, out_channels, kernel_size=3)
        self.use_shortcut = shortcut and (in_channels == out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.cv2(self.cv1(x))
        if self.use_shortcut:
            out = out + x
        return out


class C2f(nn.Module):
    """
    C2f (Cross Stage Partial with 2 convolutions) — fitur utama YOLOv8.

    Menggantikan C3 dari YOLOv5. Membagi feature map menjadi dua bagian,
    satu melewati bottleneck blocks, lalu digabungkan (concat) untuk
    gradient flow yang lebih baik.

    Struktur:
        x → Conv1x1 → split → [chunk0, chunk1]
                                   │
                               Bottleneck × n → [chunk1, bn1, bn2, ...]
                                   │
                               Concat all → Conv1x1 → output

    Args:
        in_channels: Jumlah channel input.
        out_channels: Jumlah channel output.
        n: Jumlah Bottleneck blocks (default 1).
        shortcut: Gunakan shortcut di Bottleneck.
        expansion: Rasio ekspansi channel.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        n: int = 1,
        shortcut: bool = False,
        expansion: float = 0.5,
    ):
        super().__init__()
        self.hidden_channels = int(out_channels * expansion)

        # Conv awal: menghasilkan 2 * hidden channels
        self.cv1 = ConvBnAct(in_channels, 2 * self.hidden_channels, kernel_size=1)

        # Conv akhir: menggabungkan semua chunks
        # Total channels = (n + 2) * hidden_channels
        self.cv2 = ConvBnAct(
            (n + 2) * self.hidden_channels, out_channels, kernel_size=1
        )

        # Bottleneck blocks
        self.bottlenecks = nn.ModuleList(
            Bottleneck(
                self.hidden_channels,
                self.hidden_channels,
                shortcut=shortcut,
                expansion=1.0,
            )
            for _ in range(n)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Split menjadi 2 chunks
        y = self.cv1(x)
        y = list(y.chunk(2, dim=1))

        # Pass melalui bottleneck blocks, kumpulkan semua output
        for bn in self.bottlenecks:
            y.append(bn(y[-1]))

        # Concat semua dan compress
        return self.cv2(torch.cat(y, dim=1))


class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling - Fast (SPPF).

    Memperluas receptive field menggunakan max pooling bertingkat.
    Versi cepat dari SPP: 3 kali max pool 5×5 berturutan
    (equivalen dengan SPP kernel 5, 9, 13).

    Diterapkan pada feature terakhir backbone (C5) untuk menangkap
    konteks multi-scale sebelum masuk neck.

    Args:
        in_channels: Jumlah channel input.
        out_channels: Jumlah channel output.
        kernel_size: Ukuran kernel max pooling (default 5).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
    ):
        super().__init__()
        hidden_channels = in_channels // 2

        self.cv1 = ConvBnAct(in_channels, hidden_channels, kernel_size=1)
        self.cv2 = ConvBnAct(hidden_channels * 4, out_channels, kernel_size=1)
        self.pool = nn.MaxPool2d(
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        p1 = self.pool(x)
        p2 = self.pool(p1)
        p3 = self.pool(p2)
        return self.cv2(torch.cat([x, p1, p2, p3], dim=1))


class Concat(nn.Module):
    """
    Concatenation layer sepanjang dimensi tertentu.

    Args:
        dim: Dimensi untuk concat (default 1 = channel).
    """

    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat(x, dim=self.dim)


if __name__ == "__main__":
    print("=== Test Building Blocks ===\n")

    # Test ConvBnAct
    cba = ConvBnAct(64, 128, kernel_size=3)
    x = torch.randn(1, 64, 80, 80)
    out = cba(x)
    print(f"ConvBnAct: {x.shape} → {out.shape}")

    # Test Bottleneck
    bn = Bottleneck(128, 128, shortcut=True)
    out2 = bn(out)
    print(f"Bottleneck: {out.shape} → {out2.shape}")

    # Test C2f
    c2f = C2f(128, 128, n=2, shortcut=True)
    out3 = c2f(out)
    print(f"C2f (n=2): {out.shape} → {out3.shape}")

    # Test SPPF
    sppf = SPPF(128, 128)
    out4 = sppf(out)
    print(f"SPPF: {out.shape} → {out4.shape}")

    print("\nSemua blocks berhasil!")
