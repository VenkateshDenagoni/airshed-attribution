"""Compact 3-layer PyTorch Spatiotemporal Attention-DAE (<50K params) for sensor repair."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class AttentionBlock(nn.Module):
    """Lightweight pre-norm self-attention + FFN block over temporal context tokens."""

    def __init__(self, d_model: int = 40, n_heads: int = 4, d_ff: int = 80, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class SensorAttentionDAE(nn.Module):
    """3-layer Spatiotemporal Attention Denoising Autoencoder (<50K params).

    Takes a window of ``n_tokens`` temporal steps centered at ``center_idx`` (tau=0)
    containing masked station z-scores, spatial peer anomalies, co-located gases,
    meteorology, and linear-interpolation anchors; outputs standardized PM2.5 and
    sensor-spike logit at the center step.
    """

    def __init__(
        self,
        in_features: int,
        n_stations: int = 32,
        n_tokens: int = 13,
        center_idx: int = 6,
        d_model: int = 40,
        n_heads: int = 4,
        d_ff: int = 80,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.center_idx = center_idx
        self.encoder = nn.Sequential(
            nn.Linear(in_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Embedding(n_tokens, d_model)
        self.station_emb = nn.Embedding(n_stations, d_model)
        self.attn_layer1 = AttentionBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.attn_layer2 = AttentionBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        station_idx: torch.Tensor,
        lin_anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass: ``x_seq`` shape ``(B, L, F)``, ``station_idx`` ``(B,)``, ``lin_anchor`` ``(B,)``."""
        bsz, seq_len, _ = x_seq.shape
        pos_ids = torch.arange(seq_len, device=x_seq.device).unsqueeze(0).expand(bsz, seq_len)
        st_e = self.station_emb(station_idx).unsqueeze(1)
        h = self.encoder(x_seq) + self.pos_emb(pos_ids) + st_e
        h = self.attn_layer1(h)
        h = self.attn_layer2(h)
        center_h = h[:, self.center_idx, :]
        out = self.decoder(center_h)
        pm25_z_hat = lin_anchor + out[:, 0]
        spike_logit = out[:, 1]
        return pm25_z_hat, spike_logit

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def detect_stuck_flatlines(values: np.ndarray, min_run: int = 6) -> np.ndarray:
    """Flag consecutive identical non-NaN sensor readings of length >= ``min_run``."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    flags = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if not np.isfinite(arr[i]):
            i += 1
            continue
        j = i + 1
        while j < n and np.isfinite(arr[j]) and arr[j] == arr[i]:
            j += 1
        if j - i >= min_run:
            flags[i:j] = True
        i = j
    return flags


def detect_physical_faults(values: np.ndarray, min_val: float = 0.5, max_val: float = 500.0) -> np.ndarray:
    """Flag physically implausible or stuck PM2.5 readings."""
    arr = np.asarray(values, dtype=np.float64)
    out_of_bounds = np.isfinite(arr) & ((arr < min_val) | (arr > max_val))
    stuck = detect_stuck_flatlines(arr, min_run=6)
    return out_of_bounds | stuck
