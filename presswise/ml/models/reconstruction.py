"""
PRESSWISE — Sparse-to-Dense Pressure Reconstruction Model
===========================================================
CNN Encoder-Decoder (U-Net style) for reconstructing dense 128×128 pressure maps
from sparse 32×32 textile sensor readings.

Architecture:
  - Encoder: 4 downsampling stages with residual connections
  - Bottleneck: dilated convolutions for large receptive field
  - Decoder: bilinear upsampling + skip connections
  - Output: sigmoid-activated 128×128 pressure map
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class ConvBnRelu(nn.Module):
    """Conv2d + BatchNorm + ReLU block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding * dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    """Residual block with two ConvBnRelu layers."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.conv1 = ConvBnRelu(channels, channels, dilation=dilation, padding=dilation)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.conv2(out)
        return self.relu(out + residual)


class EncoderBlock(nn.Module):
    """Encoder stage: ConvBnRelu + residual + MaxPool."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = ConvBnRelu(in_ch, out_ch)
        self.res = ResidualBlock(out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv(x)
        x = self.res(x)
        return self.pool(x), x  # downsampled, skip


class DecoderBlock(nn.Module):
    """Decoder stage: bilinear upsample + skip concat + ConvBnRelu."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            ConvBnRelu(in_ch + skip_ch, out_ch),
            ConvBnRelu(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

class PressureReconstructionNet(nn.Module):
    """
    Sparse-to-Dense Pressure Reconstruction Network.

    Input:  (B, 1, 32, 32)  — sparse sensor map (values in [0, 1])
    Output: (B, 1, 128, 128) — reconstructed dense map (values in [0, 1])

    Total parameters: ~2.1M (suitable for edge deployment)
    """

    BASE_CHANNELS = [32, 64, 128, 256]

    def __init__(self, base_channels: Optional[List[int]] = None) -> None:
        super().__init__()
        ch = base_channels or self.BASE_CHANNELS

        # Initial projection
        self.stem = ConvBnRelu(1, ch[0])

        # Encoder
        self.enc1 = EncoderBlock(ch[0], ch[0])
        self.enc2 = EncoderBlock(ch[0], ch[1])
        self.enc3 = EncoderBlock(ch[1], ch[2])

        # Bottleneck with dilated convolutions
        self.bottleneck = nn.Sequential(
            ResidualBlock(ch[2], dilation=1),
            ResidualBlock(ch[2], dilation=2),
            ResidualBlock(ch[2], dilation=4),
            ResidualBlock(ch[2], dilation=2),
        )

        # Decoder (note: we upsample past the encoder stages to reach 128×128)
        self.dec3 = DecoderBlock(ch[2], ch[2], ch[1])
        self.dec2 = DecoderBlock(ch[1], ch[1], ch[0])
        self.dec1 = DecoderBlock(ch[0], ch[0], ch[0])

        # Extra upsampling layers to go from 32 → 128
        self.up4 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(ch[0], ch[0]),
        )
        self.up5 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBnRelu(ch[0], ch[0] // 2),
        )

        # Output head
        self.head = nn.Sequential(
            nn.Conv2d(ch[0] // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (B, 1, 32, 32) sparse sensor map, values in [0, 1].

        Returns:
            (B, 1, 128, 128) dense pressure map, values in [0, 1].
        """
        # Stem
        x = self.stem(x)               # (B, 32, 32, 32)

        # Encode
        x, s1 = self.enc1(x)           # (B, 32, 16, 16), skip s1 (B, 32, 32, 32)
        x, s2 = self.enc2(x)           # (B, 64, 8, 8),  skip s2 (B, 64, 16, 16)
        x, s3 = self.enc3(x)           # (B, 128, 4, 4), skip s3 (B, 128, 8, 8)

        # Bottleneck
        x = self.bottleneck(x)         # (B, 128, 4, 4)

        # Decode
        x = self.dec3(x, s3)           # (B, 64, 8, 8)
        x = self.dec2(x, s2)           # (B, 32, 16, 16)
        x = self.dec1(x, s1)           # (B, 32, 32, 32)

        # Additional upsampling to 128×128
        x = self.up4(x)                # (B, 32, 64, 64)
        x = self.up5(x)                # (B, 16, 128, 128)

        return self.head(x)            # (B, 1, 128, 128)

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Loss Function
# ---------------------------------------------------------------------------

class ReconstructionLoss(nn.Module):
    """
    Combined L1 + SSIM loss for pressure map reconstruction.

    L1 handles absolute pressure accuracy.
    SSIM preserves spatial pressure gradients (anatomical structure).
    """

    def __init__(self, l1_weight: float = 0.7, ssim_weight: float = 0.3) -> None:
        super().__init__()
        self.l1_weight = l1_weight
        self.ssim_weight = ssim_weight
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1_loss = self.l1(pred, target)
        ssim_loss = 1.0 - self._ssim(pred, target)
        return self.l1_weight * l1_loss + self.ssim_weight * ssim_loss

    @staticmethod
    def _ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
        """Simplified single-scale SSIM."""
        C1, C2 = 0.01**2, 0.03**2
        pad = window_size // 2

        # Use average pooling as a surrogate for Gaussian window
        mu_x = F.avg_pool2d(pred, window_size, stride=1, padding=pad)
        mu_y = F.avg_pool2d(target, window_size, stride=1, padding=pad)

        sigma_x = F.avg_pool2d(pred**2, window_size, stride=1, padding=pad) - mu_x**2
        sigma_y = F.avg_pool2d(target**2, window_size, stride=1, padding=pad) - mu_y**2
        sigma_xy = F.avg_pool2d(pred * target, window_size, stride=1, padding=pad) - mu_x * mu_y

        ssim = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / (
            (mu_x**2 + mu_y**2 + C1) * (sigma_x + sigma_y + C2)
        )
        return ssim.mean()


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = PressureReconstructionNet()
    print(f"PressureReconstructionNet — {model.n_parameters:,} parameters")

    dummy = torch.zeros(2, 1, 32, 32)
    out = model(dummy)
    print(f"Input: {dummy.shape}  →  Output: {out.shape}")
    assert out.shape == (2, 1, 128, 128), "Output shape mismatch"
    assert out.min() >= 0.0 and out.max() <= 1.0, "Output out of [0,1]"
    print("✅ Shape and value range checks passed")
