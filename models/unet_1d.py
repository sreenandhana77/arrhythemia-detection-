"""1D U-Net deep learning architecture and composite loss for noise-aware ECG denoising."""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock1D(nn.Module):
    """Double 1D convolution block with BatchNorm, ReLU, and optional Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        layers: List[nn.Module] = [
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        layers.extend(
            [
                nn.Conv1d(out_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet1D(nn.Module):
    """1D U-Net with skip connections for ECG waveform denoising.

    Safely handles arbitrary and odd sequence lengths by reflecting/padding to a multiple
    of 2^depth internally and cropping the output back to the exact input sequence length.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.depth = depth

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        enc_channels: List[int] = []
        for level in range(depth):
            out_ch = base_channels * (2 ** level)
            self.encoders.append(ConvBlock1D(ch, out_ch, kernel_size=5, dropout=dropout if level >= 2 else 0.0))
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))
            enc_channels.append(out_ch)
            ch = out_ch

        bottleneck_ch = base_channels * (2 ** depth)
        self.bottleneck = ConvBlock1D(ch, bottleneck_ch, kernel_size=5, dropout=dropout)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_in_ch = bottleneck_ch
        for level in reversed(range(depth)):
            skip_ch = enc_channels[level]
            self.upconvs.append(nn.ConvTranspose1d(dec_in_ch, skip_ch, kernel_size=2, stride=2))
            self.decoders.append(
                ConvBlock1D(skip_ch * 2, skip_ch, kernel_size=5, dropout=dropout if level >= 2 else 0.0)
            )
            dec_in_ch = skip_ch

        self.out_conv = nn.Conv1d(base_channels, in_channels, kernel_size=1)

    def _pad_to_multiple(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        orig_len = x.shape[-1]
        divisor = 2 ** self.depth
        rem = orig_len % divisor
        if rem == 0:
            return x, orig_len
        pad_len = divisor - rem
        mode = "reflect" if orig_len > pad_len else "replicate"
        x_padded = F.pad(x, (0, pad_len), mode=mode)
        return x_padded, orig_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"UNet1D expects 3D tensor [B, C, L], got shape {tuple(x.shape)}.")
        x_padded, orig_len = self._pad_to_multiple(x)

        skips: List[torch.Tensor] = []
        cur = x_padded
        for enc, pool in zip(self.encoders, self.pools):
            feat = enc(cur)
            skips.append(feat)
            cur = pool(feat)

        cur = self.bottleneck(cur)

        for upconv, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            cur = upconv(cur)
            if cur.shape[-1] != skip.shape[-1]:
                diff = skip.shape[-1] - cur.shape[-1]
                if diff > 0:
                    cur = F.pad(cur, (0, diff))
                else:
                    cur = cur[..., : skip.shape[-1]]
            cur = torch.cat([cur, skip], dim=1)
            cur = dec(cur)

        out = self.out_conv(cur)
        return out[..., :orig_len]


class CombinedDenoisingLoss(nn.Module):
    """Composite ECG reconstruction loss combining MSE, L1, and cosine waveform similarity."""

    def __init__(
        self,
        mse_weight: float = 0.65,
        l1_weight: float = 0.25,
        cosine_weight: float = 0.10,
    ) -> None:
        super().__init__()
        self.mse_weight = mse_weight
        self.l1_weight = l1_weight
        self.cosine_weight = cosine_weight
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse_loss = self.mse(pred, target)
        l1_loss = self.l1(pred, target)

        pred_flat = pred.flatten(start_dim=1)
        target_flat = target.flatten(start_dim=1)
        pred_centered = pred_flat - pred_flat.mean(dim=1, keepdim=True)
        target_centered = target_flat - target_flat.mean(dim=1, keepdim=True)
        cos_sim = F.cosine_similarity(pred_centered, target_centered, dim=1, eps=1e-8)
        wave_loss = torch.mean(1.0 - cos_sim)

        return self.mse_weight * mse_loss + self.l1_weight * l1_loss + self.cosine_weight * wave_loss

