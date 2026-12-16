# Graph and attention layers shared by the OD models (MPGCN, ODformer).

import math

import numpy as np
import torch
from torch import nn

# `chebyshev_basis` and `ChebConv2D`: the 2D graph convolution of MGCNN (Monti et al. 2017) that ODformer (eq. 9)
# and MPGCN use: H' = sum_ij T_i(L_origin) H T_j(L_destination) W_ij, propagating along origins and destinations.

def scaled_laplacian(adjacency: np.ndarray) -> np.ndarray:
    """
    L~ = 2 L / lambda_max - I with L = I - D^-1/2 A D^-1/2 (isolated nodes get zero rows).
    """
    adjacency = np.asarray(adjacency, dtype=np.float64)
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(np.where(degree > 0, degree, 1.0)), 0.0)
    laplacian = np.eye(len(adjacency)) - inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]
    lambda_max = max(float(np.linalg.eigvalsh((laplacian + laplacian.T) / 2).max()), 1e-6)
    return 2.0 * laplacian / lambda_max - np.eye(len(adjacency))

def chebyshev_basis(adjacency: np.ndarray, order: int) -> torch.Tensor:
    """(order, N, N) Chebyshev polynomials T_0..T_{order-1} of the scaled Laplacian."""
    scaled = scaled_laplacian(adjacency)
    basis = [np.eye(len(scaled)), scaled]
    while len(basis) < order:
        basis.append(2 * scaled @ basis[-1] - basis[-2])
    return torch.as_tensor(np.stack(basis[:order]), dtype=torch.float32)


class ChebConv2D(nn.Module):
    """
    2D Chebyshev graph convolution over OD matrices: (B, N, N, C_in) -> (B, N, N, C_out).
    """

    def __init__(self, in_channels: int, out_channels: int, origin_basis: torch.Tensor,
                 destination_basis: torch.Tensor | None = None):
        super().__init__()
        destination_basis = origin_basis if destination_basis is None else destination_basis
        self.register_buffer("origin_basis", origin_basis)
        self.register_buffer("destination_basis", destination_basis)
        k_o, k_d = len(origin_basis), len(destination_basis)
        self.weight = nn.Parameter(torch.empty(k_o, k_d, in_channels, out_channels))
        nn.init.xavier_uniform_(self.weight.view(-1, in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = 0
        for i, t_o in enumerate(self.origin_basis):
             # T_i(L_origin) X
            left = torch.einsum('nm,bmjc->bnjc', t_o, x)
            for j, t_d in enumerate(self.destination_basis):
                # ... T_j(L_destination)
                right = torch.einsum('bnjc,jm->bnmc', left, t_d)
                out = out + right @ self.weight[i, j]
        return out + self.bias


# `AxialODAttention`: ODformer's OD Attention (§4.2.1) as attention among pairs that share a destination (origin
# attention) and among pairs that share an origin (destination attention). It uses shared d_model projections
# rather than the paper's N x N x N' weight tensors, so parameters do not grow with N. Optional entropy-based query
# sparsification keeps the u = ceil(ln N) most informative queries, as in the paper.

class AxialODAttention(nn.Module):
    """
    Attention along the origin axis and then the destination axis of (B, N, N, d) pair embeddings.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0, sparse_queries: bool = False):
        super().__init__()
        if d_model % n_heads:
            raise ValueError('d_model must be divisible by n_heads.')
        self.n_heads, self.sparse_queries = n_heads, sparse_queries
        self.origin = nn.ModuleDict({k: nn.Linear(d_model, d_model) for k in ("q", "k", "v", "o")})
        self.destination = nn.ModuleDict({k: nn.Linear(d_model, d_model) for k in ("q", "k", "v", "o")})
        self.dropout = nn.Dropout(dropout)

    def _attend(self, x: torch.Tensor, proj: nn.ModuleDict) -> torch.Tensor:
        """
        Self-attention over the second-to-last axis of x: (M, S, d) -> (M, S, d).
        """
        m, s, d = x.shape
        h = self.n_heads
        q, k, v = (proj[n](x).view(m, s, h, d // h).transpose(1, 2) for n in ('q', 'k', 'v'))
        if not (self.sparse_queries and s > 2):
            # Fused kernel: the same softmax(q k^T / sqrt(d / h)) v without the (M, h, S, S) score and probability
            # tensors (14 GB each for SWITCH at 5 minutes: M = 288 steps x 145 routers).
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            return proj['o'](self.dropout(out.transpose(1, 2).reshape(m, s, d)))
        probs = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(d // h), dim=-1)  # (M, h, S, S)
        out = probs @ v
        if self.sparse_queries and s > 2:
            # Keep the u lowest-entropy (most informative) queries; the rest contribute nothing (paper §4.2.1).
            u = max(1, math.ceil(math.log(s)))
            # (M, h, S)
            entropy = -(probs * torch.log(probs + 1e-9)).sum(-1)
            keep = torch.zeros_like(entropy).scatter_(-1, entropy.topk(u, dim=-1, largest=False).indices, 1.0)
            out = out * keep.unsqueeze(-1)
        return proj['o'](self.dropout(out.transpose(1, 2).reshape(m, s, d)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _, d = x.shape
        # Origin attention: for each destination, pairs from different origins attend to each other.
        by_destination = x.permute(0, 2, 1, 3).reshape(b * n, n, d)
        x = x + self._attend(by_destination, self.origin).view(b, n, n, d).permute(0, 2, 1, 3)
        # Destination attention: for each origin, pairs to different destinations attend to each other.
        by_origin = x.reshape(b * n, n, d)
        return x + self._attend(by_origin, self.destination).view(b, n, n, d)


# `find_periods` and `period_mask`: ODformer's periodicity extractor (moving-average detrend + FFT autocorrelation,
# top-k lags) and PeriodSparse self-attention masks, where head h attends to steps j with (i - j) mod P_h = 0, j <= i.


def find_periods(x: torch.Tensor, k: int, window: int | None = None) -> list[int]:
    """
    Top-k autocorrelation lags of x (M, L, C) after removing a centred moving average.
    """
    length = x.shape[1]
    if length < 3:
        return [1] * k
    window = window or max(3, (length // 4) | 1)
    # (M, L)
    series = x.detach().float().mean(dim=-1)
    padded = torch.nn.functional.pad(series[:, None], (window // 2, window - 1 - window // 2), mode="replicate")
    trend = torch.nn.functional.avg_pool1d(padded, window, stride=1)[:, 0]
    detrended = (series - trend).cpu()
    spectrum = torch.fft.rfft(detrended, n=2 * length)
    autocorrelation = torch.fft.irfft(spectrum * spectrum.conj(), n=2 * length)[:, :length].mean(dim=0)
    candidates = autocorrelation[1: length - 1]
    top = candidates.topk(min(k, len(candidates))).indices + 1
    periods = [int(p) for p in top]
    return (periods * k)[:k] if periods else [1] * k


def period_mask(length_q: int, length_k: int, periods: list[int], device, causal: bool = True) -> torch.Tensor:
    """
    (heads, Lq, Lk) boolean mask, True where attention is *blocked*; head h uses period periods[h].
    """
    i = torch.arange(length_q, device=device)[:, None] + (length_k - length_q)
    j = torch.arange(length_k, device=device)[None, :]
    masks = []
    for period in periods:
        allowed = ((i - j) % period == 0)
        if causal:
            allowed &= j <= i
        allowed |= i == j
        masks.append(~allowed)
    return torch.stack(masks)


class PeriodSparseAttention(nn.Module):
    """
    Multi-head self-attention over time where each head only sees steps a whole period apart (x: (M, L, d)).

    Periods are detected per window: the M sequences are consecutive groups of ``group_size`` (the OD pairs of one
    window), and each group gets its own periods. A window's forecast therefore never depends on the other windows in
    its batch, and gradient accumulation is exact. Without ``group_size`` all M sequences share one period set.
    """

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0, causal: bool = True,
                 group_size: int | None = None):
        super().__init__()
        self.n_heads, self.causal, self.group_size = n_heads, causal, group_size
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        m, length, d = x.shape
        h = self.n_heads
        group = self.group_size or m
        windows = m // group
        # (W, G, h, L, e)
        q, k, v = self.qkv(x).view(windows, group, length, 3, h, d // h).permute(3, 0, 1, 4, 2, 5)
        grouped = x.view(windows, group, length, d)
        # Fused kernel: same masked softmax attention, without separate score, mask and softmax tensors. It takes
        # 4-D (sequences, heads, L, e) inputs only (5-D ones fall back to materializing the (W, G, h, L, L) scores,
        # 26 GB for SWITCH at 5 minutes), so one call per window, its (h, L, L) mask broadcast over its G sequences.
        out = torch.stack([
            torch.nn.functional.scaled_dot_product_attention(
                q[w], k[w], v[w],
                attn_mask=~period_mask(length, length, find_periods(grouped[w], h), x.device, self.causal)[None])
            for w in range(windows)])  # (W, G, h, L, e)
        return self.out(self.dropout(out.permute(0, 1, 3, 2, 4).reshape(m, length, d)))


def sinusoidal_encoding(length: int, d_model: int, device=None) -> torch.Tensor:
    """
    (length, d_model) sinusoidal positional encoding.
    """
    position = torch.arange(length, device=device, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    encoding = torch.zeros(length, d_model, device=device)
    encoding[:, 0::2] = torch.sin(position * rate)
    encoding[:, 1::2] = torch.cos(position * rate)[:, : d_model // 2]
    return encoding
