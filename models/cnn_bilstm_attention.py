"""CNN-BiLSTM-Attention architecture for 5-class AAMI ECG arrhythmia classification."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class AttentionPooling1D(nn.Module):
    """Trainable additive temporal attention mechanism over BiLSTM hidden states."""

    def __init__(self, input_dim: int, attention_dim: int = 64) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, attention_dim)
        self.tanh = nn.Tanh()
        self.score = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute attention-weighted context vector [B, D] and weights [B, T]."""
        energy = self.tanh(self.proj(hidden_states))
        logits = self.score(energy).squeeze(-1)
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(hidden_states * weights.unsqueeze(-1), dim=1)
        return context, weights


class CNNBiLSTMAttention(nn.Module):
    """Hybrid 1D CNN + BiLSTM + Attention classifier with Dropout for MC Dropout UQ."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 5,
        cnn_channels: Sequence[int] = (32, 64, 128),
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        attention_dim: int = 64,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        c1, c2, c3 = cnn_channels

        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels, c1, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout * 0.5),
            nn.Conv1d(c1, c2, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout * 0.75),
            nn.Conv1d(c2, c3, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Dropout(p=dropout),
        )

        self.bilstm = nn.LSTM(
            input_size=c3,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_hidden * 2
        self.post_lstm_dropout = nn.Dropout(p=dropout)
        self.attention = AttentionPooling1D(input_dim=lstm_out_dim, attention_dim=attention_dim)
        self.norm = nn.LayerNorm(lstm_out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (logits [B, num_classes], attention_weights [B, T])."""
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D input tensor, got shape {tuple(x.shape)}.")

        feats = self.cnn(x)  # [B, C, T]
        seq = feats.permute(0, 2, 1)  # [B, T, C]
        lstm_out, _ = self.bilstm(seq)
        lstm_out = self.post_lstm_dropout(lstm_out)
        context, attn_weights = self.attention(lstm_out)
        context = self.norm(context)
        logits = self.classifier(context)
        return logits, attn_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x)
        return logits

