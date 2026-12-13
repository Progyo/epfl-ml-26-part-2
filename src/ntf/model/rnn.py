"""GRU/LSTM traffic-matrix forecasters from Cash & Wyglinski, "Improving Internet Traffic Matrix Prediction via
Time Series Clustering" (arXiv:2509.15072, ICMLA 2025).

The authors did not publish code (searched GitHub, arXiv and Papers with Code, December 2026), so this is
implemented from the paper.

One recurrent model is trained per group of series. The mode decides the groups:

    entire_matrix   one model for all series ("EM" in the paper)
    local           one model per series ("GRU Local")
    source          one model per source router (source clustering, §IV-A): its row of the OD matrix, or the links
                    leaving it in a link matrix
    histogram       series clustered by the Jensen-Shannon divergence of their normalized-value histograms,
                    hierarchical clustering, one model per cluster (§IV-B)

On a link matrix the series are the link cells only; the always-zero cells get no model and forecast 0.

Paper settings: one GRU layer with hidden size 30, min-max scaling, Adam lr 1e-3, batch 32, up to 100 epochs, early
stopping with patience 5 and min delta 1e-5. The paper forecasts one step; here a linear head emits all steps.

Deviations: all groups train together in one batched module (separate weights, summed loss, shared early stopping)
instead of as separate runs. The paper cuts its dendrograms at hand-picked distances; without its exact linkage this
defaults to about sqrt(number of series) clusters, overridable with ``n_clusters`` or ``cut_distance``.
"""

from __future__ import annotations

import math

import numpy as np

from ntf.model.torch_model import TorchForecastingModel
from ntf.model.utils import series_index

MODES = ("entire_matrix", "local", "source", "histogram")


def js_divergence_matrix(hist: np.ndarray) -> np.ndarray:
    """Pairwise Jensen-Shannon divergences (base 2, in [0, 1]) between the rows of ``hist`` (n, bins), sums of 1."""
    p, q = hist[:, None, :], hist[None, :, :]
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.where(p > 0, p * np.log2(p / m), 0.0).sum(-1)
        kl_qm = np.where(q > 0, q * np.log2(q / m), 0.0).sum(-1)
    divergence = np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0)
    np.fill_diagonal(divergence, 0.0)
    return divergence


def histogram_groups(scaled: np.ndarray, bins: int = 50, method: str = "ward", n_clusters: int | None = None,
                     cut_distance: float | None = None) -> list[np.ndarray]:
    """Cluster series (columns of ``scaled``, values in [0, 1]) by the JS divergence of their histograms; returns
    column indices per cluster."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    n_series = scaled.shape[1]
    if n_series < 2:
        return [np.arange(n_series)]
    edges = np.linspace(0.0, 1.0, bins + 1)
    hist = np.stack([np.histogram(np.clip(scaled[:, p], 0, 1), bins=edges)[0] for p in range(n_series)])
    hist = hist / np.maximum(hist.sum(axis=1, keepdims=True), 1)
    tree = linkage(squareform(js_divergence_matrix(hist), checks=False), method=method)
    if cut_distance is not None:
        labels = fcluster(tree, t=cut_distance, criterion="distance")
    else:
        labels = fcluster(tree, t=n_clusters or max(2, round(math.sqrt(n_series))), criterion="maxclust")
    return [np.flatnonzero(labels == c) for c in np.unique(labels)]


def _group_rnn_module(groups, n_series, horizon, hidden, layers, cell):
    """One batched recurrent module holding separate weights for every group of flat series indices. Series in no
    group are forecast as 0."""
    import torch
    from torch import nn

    n_groups = len(groups)
    width = max(len(g) for g in groups)
    gates = 3 if cell == "gru" else 4
    index = np.full((n_groups, width), n_series)  # padded slots read an all-zero input column
    position = np.full(n_series, n_groups * width)  # series in no group read an all-zero output column
    for k, g in enumerate(groups):
        index[k, : len(g)] = g
        position[g] = k * width + np.arange(len(g))

    class GroupRNN(nn.Module):
        def __init__(self):
            super().__init__()
            bound = 1 / math.sqrt(hidden)
            sizes = [width] + [hidden] * (layers - 1)
            self.w_ih = nn.ParameterList(nn.Parameter(torch.empty(n_groups, gates * hidden, s).uniform_(-bound, bound))
                                         for s in sizes)
            self.w_hh = nn.ParameterList(nn.Parameter(torch.empty(n_groups, gates * hidden, hidden)
                                                      .uniform_(-bound, bound)) for _ in sizes)
            self.b = nn.ParameterList(nn.Parameter(torch.empty(n_groups, 2, gates * hidden).uniform_(-bound, bound))
                                      for _ in sizes)
            self.w_out = nn.Parameter(torch.empty(n_groups, width * horizon, hidden).uniform_(-bound, bound))
            self.b_out = nn.Parameter(torch.zeros(n_groups, width * horizon))
            self.register_buffer("index", torch.as_tensor(index))
            self.register_buffer("position", torch.as_tensor(position))

        def forward(self, x):  # (B, L, N, N) -> (B, H, N, N)
            shape = x.shape
            flat = x.reshape(shape[0], shape[1], -1)
            flat = torch.cat([flat, flat.new_zeros(shape[0], shape[1], 1)], dim=-1)
            seq = flat[:, :, self.index]  # (B, L, K, G)
            for layer in range(layers):
                h = seq.new_zeros(shape[0], n_groups, hidden)
                c = torch.zeros_like(h)
                outputs = []
                for t in range(seq.shape[1]):
                    gx = torch.einsum("bki,koi->bko", seq[:, t], self.w_ih[layer]) + self.b[layer][:, 0]
                    gh = torch.einsum("bkh,koh->bko", h, self.w_hh[layer]) + self.b[layer][:, 1]
                    if cell == "gru":
                        rx, zx, nx = gx.chunk(3, dim=-1)
                        rh, zh, nh = gh.chunk(3, dim=-1)
                        r, z = torch.sigmoid(rx + rh), torch.sigmoid(zx + zh)
                        h = (1 - z) * torch.tanh(nx + r * nh) + z * h
                    else:
                        i, f, g, o = (gx + gh).chunk(4, dim=-1)
                        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                        h = torch.sigmoid(o) * torch.tanh(c)
                    outputs.append(h)
                seq = torch.stack(outputs, dim=1)  # (B, L, K, hidden)
            y = torch.einsum("bkh,koh->bko", h, self.w_out) + self.b_out  # (B, K, G * H)
            y = y.reshape(shape[0], n_groups, horizon, width).permute(0, 2, 1, 3).reshape(shape[0], horizon, -1)
            y = torch.cat([y, y.new_zeros(shape[0], horizon, 1)], dim=-1)
            return y[:, :, self.position].reshape(shape[0], horizon, *shape[2:])

    return GroupRNN()


class RecurrentModel(TorchForecastingModel):
    """GRU or LSTM per group of series. The paper's variants:

    ``gru_em``         RecurrentModel(..., cell="gru", mode="entire_matrix")
    ``gru_local``      RecurrentModel(..., cell="gru", mode="local")
    ``gru_source``     RecurrentModel(..., cell="gru", mode="source")
    ``gru_histogram``  RecurrentModel(..., cell="gru", mode="histogram")
    ``lstm_em``        RecurrentModel(..., cell="lstm", mode="entire_matrix")
    """

    def __init__(self, context_length: int, steps: int = 1, *, cell: str = "gru", hidden: int = 30, layers: int = 1,
                 mode: str = "entire_matrix", n_clusters: int | None = None, cut_distance: float | None = None,
                 histogram_bins: int = 50, linkage: str = "ward", scaler: str = "minmax", lr: float = 1e-3,
                 batch_size: int = 32, max_epochs: int = 100, patience: int = 5, min_delta: float = 1e-5, **kwargs):
        super().__init__(context_length, steps, scaler=scaler, lr=lr, batch_size=batch_size, max_epochs=max_epochs,
                         patience=patience, min_delta=min_delta, **kwargs)
        if cell not in ("gru", "lstm") or mode not in MODES:
            raise ValueError(f"cell must be gru or lstm and mode one of {MODES}.")
        self.cell, self.hidden, self.layers, self.mode = cell, hidden, layers, mode
        self.n_clusters, self.cut_distance, self.histogram_bins, self.linkage = (n_clusters, cut_distance,
                                                                                 histogram_bins, linkage)
        self.groups: list[np.ndarray] = []

    def prepare(self, train: np.ndarray) -> None:
        n = len(self.graph.nodes)
        index = series_index(n, self.graph.link_mask)
        if self.mode == "entire_matrix":
            self.groups = [index]
        elif self.mode == "local":
            self.groups = [np.array([p]) for p in index]
        elif self.mode == "source":
            self.groups = [g for g in (index[index // n == r] for r in range(n)) if len(g)]
        else:
            flat = train.reshape(len(train), -1)[:, index]
            low, high = flat.min(axis=0), flat.max(axis=0)
            scaled = (flat - low) / np.where(high > low, high - low, 1.0)
            self.groups = [index[g] for g in histogram_groups(scaled, self.histogram_bins, self.linkage,
                                                              self.n_clusters, self.cut_distance)]
        if self.verbose:
            sizes = [len(g) for g in self.groups]
            print(f"  [{type(self).__name__}] {self.cell}/{self.mode}: {len(sizes)} groups, "
                  f"sizes {min(sizes)}-{max(sizes)}")

    def build_module(self, train: np.ndarray):
        n_series = int(np.prod(train.shape[1:]))
        return _group_rnn_module(self.groups, n_series, self.steps, self.hidden, self.layers, self.cell)
