"""Tests for 1D U-Net, CNN-BiLSTM-Attention, and Monte Carlo Dropout uncertainty."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.cnn_bilstm_attention import CNNBiLSTMAttention
from models.uncertainty import mc_dropout_predict
from models.unet_1d import CombinedDenoisingLoss, UNet1D


def test_unet_preserves_even_and_odd_lengths() -> None:
    model = UNet1D(in_channels=1, base_channels=16, depth=4, dropout=0.1)
    loss_fn = CombinedDenoisingLoss()
    for seq_len in (256, 333, 1799, 1800, 1805):
        x = torch.randn(2, 1, seq_len)
        y = model(x)
        assert y.shape == x.shape, f"Expected output shape {x.shape}, got {y.shape}"
        loss = loss_fn(y, x)
        assert torch.isfinite(loss)


def test_classifier_outputs_five_logits_and_attention() -> None:
    model = CNNBiLSTMAttention(in_channels=1, num_classes=5, dropout=0.3)
    x = torch.randn(4, 1, 256)
    logits, attn = model.forward_with_attention(x)
    assert logits.shape == (4, 5)
    assert attn.ndim == 2 and attn.shape[0] == 4
    # Attention weights should sum to 1 along temporal axis
    assert torch.allclose(attn.sum(dim=1), torch.ones(4), atol=1e-4)


def test_mc_dropout_stochastic_passes_and_entropy() -> None:
    model = CNNBiLSTMAttention(in_channels=1, num_classes=5, dropout=0.35)
    beats = np.random.randn(6, 256).astype(np.float32)
    uq = mc_dropout_predict(model, beats, num_passes=20, device=torch.device("cpu"))

    assert uq["pass_probs"].shape == (20, 6, 5)
    assert uq["mean_probs"].shape == (6, 5)
    assert np.allclose(uq["mean_probs"].sum(axis=1), np.ones(6), atol=1e-4)
    # Stochastic passes should exhibit non-zero variance with dropout=0.35
    assert float(np.max(uq["total_variance"])) > 0.0
    assert np.all((uq["normalized_entropy"] >= 0.0) & (uq["normalized_entropy"] <= 1.0))
    assert len(uq["uncertainty_levels"]) == 6

