"""ODformer (Huang et al., "ODformer: Spatial-Temporal Transformers for Long Sequence Origin-Destination Matrix
Forecasting Against Cross Application Scenario", arXiv:2208.08218; Expert Systems with Applications, 2023).

The authors did not publish code (searched GitHub, arXiv, ScienceDirect and Papers with Code, December 2026), so
this is implemented from the paper.

Every cell of the N x N matrix at every step is a token of size d_model. The encoder and decoder alternate:

* a spatial dependency block (§4.2): M = (1 - alpha) * 2D-GCN(M) + alpha * ODAttention(M), applied per time step.
  The 2D-GCN uses the router graph's Chebyshev basis on both the source and the destination side.
* PeriodSparse self-attention over time for each cell (§4.3): each head attends only to steps a detected period
  apart. Periods are detected per window, so a forecast never depends on the other windows in its batch.
* a feed-forward layer.

The decoder is Informer-style: the last ``label_len`` context steps followed by zero placeholders for the forecast.
It adds full cross-attention to the encoder output (per cell), and a linear head reads off the forecasts.

Paper training (§5.2.2): clip at the 98th percentile, fill gaps from neighbours, natural log, split 6:2:2, Adam
lr 1e-4, batch 16, early stopping within 8 epochs. The model applies log1p (the paper's natural log, kept finite at
zero) and no further scaling; clipping and gap filling are left to the data.

Deviations, all because the paper's code is not public or would not scale with N:
* OD Attention uses shared d_model projections along the source and destination axes (`layers.AxialODAttention`)
  instead of W in R^{N x N x N'}; entropy-based query sparsification is optional (``sparse_queries``).
* The number of PeriodSparse heads is fixed (``n_heads``), and each head gets one of the top-k autocorrelation
  periods.
* Cross-attention is full (the paper does not specify its sparsity); the encoder is short.
* Learned source and destination embeddings are added so that cells are distinguishable.
* Unstated paper defaults are prototype choices: d_model 32, 2 encoder layers, 1 decoder layer, Chebyshev order 2,
  alpha 0.5.

Memory: with ``checkpoint`` each spatial block and temporal layer keeps only its input during training and recomputes
the rest in the backward pass (same results, about a third more compute). Default: on when the encoder holds more
than 1 million tokens (context x N^2; on SWITCH, 96 steps x 145^2 = 2.0 million tokens need about 25 GB of
activations without it, more than a 24 GB GPU has, and about 10 GB with it).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as recompute

from ntf.model.layers import AxialODAttention, ChebConv2D, PeriodSparseAttention, chebyshev_basis, sinusoidal_encoding
from ntf.model.torch_model import TorchForecastingModel


class SpatialBlock(nn.Module):
    """(1 - alpha) * 2D-GCN + alpha * OD Attention, with residual and layer norm: (M, N, N, d) -> same."""

    def __init__(self, d_model, basis, alpha, n_heads, dropout, sparse_queries):
        super().__init__()
        self.alpha = alpha
        self.gcn = ChebConv2D(d_model, d_model, basis, basis)
        self.attention = AxialODAttention(d_model, n_heads, dropout, sparse_queries)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        mixed = (1 - self.alpha) * self.gcn(x) + self.alpha * (self.attention(x) - x)
        return self.norm(x + self.dropout(mixed))


class TemporalLayer(nn.Module):
    """PeriodSparse self-attention (+ optional cross-attention) and feed-forward over time: (M, L, d) -> same."""

    def __init__(self, d_model, n_heads, dropout, cross: bool, group_size: int):
        super().__init__()
        self.self_attention = PeriodSparseAttention(d_model, n_heads, dropout, causal=True, group_size=group_size)
        self.cross = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True) if cross else None
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(2 * d_model, d_model))
        self.norms = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(3 if cross else 2))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory=None):
        x = self.norms[0](x + self.dropout(self.self_attention(x)))
        if self.cross is not None:
            x = self.norms[1](x + self.dropout(self.cross(x, memory, memory, need_weights=False)[0]))
        return self.norms[-1](x + self.dropout(self.ff(x)))


class ODformerModule(nn.Module):
    def __init__(self, n_nodes, horizon, label_len, d_model, n_heads, enc_layers, dec_layers, basis, alpha,
                 dropout, sparse_queries, checkpoint: bool = False):
        super().__init__()
        self.horizon, self.label_len, self.d_model, self.checkpoint = horizon, label_len, d_model, checkpoint
        self.value = nn.Linear(1, d_model)
        self.origin = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        self.destination = nn.Parameter(torch.randn(n_nodes, d_model) * 0.02)
        spatial = lambda: SpatialBlock(d_model, basis, alpha, n_heads, dropout, sparse_queries)
        self.enc_spatial = nn.ModuleList(spatial() for _ in range(enc_layers))
        self.enc_temporal = nn.ModuleList(TemporalLayer(d_model, n_heads, dropout, cross=False, group_size=n_nodes ** 2)
                                          for _ in range(enc_layers))
        self.dec_spatial = spatial()
        self.dec_temporal = nn.ModuleList(TemporalLayer(d_model, n_heads, dropout, cross=True, group_size=n_nodes ** 2)
                                          for _ in range(dec_layers))
        self.head = nn.Linear(d_model, 1)

    def _embed(self, x, offset):  # (B, T, N, N) -> (B, T, N, N, d)
        positions = sinusoidal_encoding(offset + x.shape[1], self.d_model, x.device)[offset:]
        tokens = self.value(x.unsqueeze(-1)) + positions[None, :, None, None]
        return tokens + self.origin[:, None] + self.destination[None, :]

    @staticmethod
    def _spatial(block, h):
        b, t, n, _, d = h.shape
        return block(h.reshape(b * t, n, n, d)).view(b, t, n, n, d)

    @staticmethod
    def _to_pairs(h):  # (B, T, N, N, d) -> (B * N * N, T, d)
        b, t, n, _, d = h.shape
        return h.permute(0, 2, 3, 1, 4).reshape(b * n * n, t, d)

    def _layer(self, layer, *inputs):
        """layer(*inputs), recomputed in the backward pass instead of kept when checkpointing (RNG state restored)."""
        if self.checkpoint and self.training and torch.is_grad_enabled():
            return recompute(layer, *inputs, use_reentrant=False)
        return layer(*inputs)

    def forward(self, x):  # (B, L, N, N) -> (B, H, N, N)
        b, length, n, _ = x.shape
        h = self._embed(x, 0)
        for spatial, temporal in zip(self.enc_spatial, self.enc_temporal):
            h = self._layer(lambda v, block=spatial: self._spatial(block, v), h)
            h = self._layer(temporal, self._to_pairs(h)).view(b, n, n, length, -1).permute(0, 3, 1, 2, 4)
        memory = self._to_pairs(h)

        start = x[:, -self.label_len:]
        decoder_in = torch.cat([start, start.new_zeros(b, self.horizon, n, n)], dim=1)
        d = self._layer(lambda v: self._spatial(self.dec_spatial, v), self._embed(decoder_in, length - self.label_len))
        d = self._to_pairs(d)
        for temporal in self.dec_temporal:
            d = self._layer(temporal, d, memory)
        out = self.head(d[:, -self.horizon:]).view(b, n, n, self.horizon)
        return out.permute(0, 3, 1, 2)


class ODformer(TorchForecastingModel):
    def __init__(self, context_length: int, steps: int = 1, *, d_model: int = 32, n_heads: int = 4,
                 enc_layers: int = 2, dec_layers: int = 1, label_len: int | None = None, cheb_order: int = 2,
                 alpha: float = 0.5, dropout: float = 0.1, sparse_queries: bool = False,
                 checkpoint: bool | None = None, scaler: str = "log", lr: float = 1e-4,
                 batch_size: int = 16, max_epochs: int = 8, patience: int = 3, **kwargs):
        super().__init__(context_length, steps, scaler=scaler, lr=lr, batch_size=batch_size,
                         max_epochs=max_epochs, patience=patience, **kwargs)
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be in [0, 1].")
        self.d_model, self.n_heads, self.enc_layers, self.dec_layers = d_model, n_heads, enc_layers, dec_layers
        self.label_len = label_len or max(1, context_length // 2)
        self.cheb_order, self.alpha, self.dropout, self.sparse_queries = cheb_order, alpha, dropout, sparse_queries
        self.checkpoint = checkpoint  # None: decided in build_module from the encoder's size

    def build_module(self, train: np.ndarray):
        basis = chebyshev_basis(self.graph.adjacency.astype(float), self.cheb_order)
        n = len(self.graph.nodes)
        checkpoint = self.checkpoint if self.checkpoint is not None else self.context_length * n * n > 1_000_000
        return ODformerModule(n, self.steps, self.label_len, self.d_model, self.n_heads, self.enc_layers,
                              self.dec_layers, basis, self.alpha, self.dropout, self.sparse_queries, checkpoint)
