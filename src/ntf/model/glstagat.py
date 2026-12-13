"""GLSTaGAT (Xing et al., "Global-local Spatial-temporal Aware Graph Attention Network for Network Traffic
Forecasting", arXiv:2505.07034; v1 was titled "NetSight"), turned into an OD forecaster with the gravity model.

The authors did not publish code (searched GitHub, arXiv and Papers with Code, December 2026), so this is
implemented from the paper.

GLSTaGAT forecasts per-router features (T, N, d); as in the paper, d = 2: outgoing and incoming traffic. The OD
matrix is reduced to those totals, GLSTaGAT forecasts them, and the gravity model rebuilds the OD matrix,
T_ij = out_i * in_j / total. This only makes sense for real OD matrices: rebuilding link loads from router totals
with the gravity model is meaningless, so a link matrix is refused.

1. Spatio-temporal graph (§IV-A): A_ST = A_S + A_T, where A_S is the router graph and A_T = 1 / DTW distance between
   the routers' training series, averaged over features. The top p% of entries become 1 (p = 50).
2. Spatial blocks (§IV-B), stacked with skip connections: feed-forward + ReLU; multi-head graph attention over A_ST
   with a residual; node normalization (per-node mean and std over time and features, then per-node scale and shift).
3. Global pooling: a learned N x 1 weighting gives one "super node" per step.
4. Temporal modeling (§IV-C): sinusoidal position encoding and a transformer encoder (2 layers, hidden 64, FF 128),
   applied to every node's local sequence and to the super-node sequence; the two are summed.
5. Prediction (§IV-D): autoregressive attention. The query is the latest row and the keys and values are all earlier
   rows; each new row is appended and a linear layer maps it to the forecast. Training uses Huber loss and Adam.

Deviations: the paper does not give the number of blocks, heads or inner sizes; this uses 2 blocks, 4 heads and
d = 64. Its FastDTW is replaced by an exact DTW with a Sakoe-Chiba band on z-scored, block-averaged training series
(at most ``dtw_points`` points). A_T is divided by its largest off-diagonal value before being added to the 0/1 A_S,
so the two are on one scale.
"""

from __future__ import annotations

import numpy as np

from ntf.model.torch_model import TorchForecastingModel
from ntf.model.utils import gravity_recompose, od_to_nodes


def dtw_distances(series: np.ndarray, band: float = 0.1) -> np.ndarray:
    """
    Pairwise DTW distances between the rows of ``series`` (N, T), Sakoe-Chiba band of ``band`` * T.
    """
    n, length = series.shape
    i_idx, j_idx = np.triu_indices(n, k=1)
    a, b = series[i_idx], series[j_idx]  # (P, T)
    width = max(1, int(band * length))
    previous = np.full((len(i_idx), length + 1), np.inf)  # DP row t - 1 (only two rows are kept)
    previous[:, 0] = 0.0
    for t in range(1, length + 1):
        current = np.full_like(previous, np.inf)
        for s in range(max(1, t - width), min(length, t + width) + 1):
            step = np.abs(a[:, t - 1] - b[:, s - 1])
            current[:, s] = step + np.minimum(np.minimum(previous[:, s], current[:, s - 1]), previous[:, s - 1])
        previous = current
    distances = np.zeros((n, n))
    distances[i_idx, j_idx] = distances[j_idx, i_idx] = previous[:, length]
    return distances


def spatio_temporal_graph(values: np.ndarray, adjacency: np.ndarray | None, top_percent: float = 50.0,
                          dtw_points: int = 192) -> np.ndarray:
    """Binary A_ST (with self loops) from training node series ``values`` (T, N, F)."""
    t, n, f = values.shape
    block = max(1, t // dtw_points)
    usable = (t // block) * block
    reduced = values[-usable:].reshape(-1, block, n, f).mean(axis=1)  # (T', N, F)
    reduced = (reduced - reduced.mean(axis=0)) / np.where(reduced.std(axis=0) > 0, reduced.std(axis=0), 1.0)
    distance = np.mean([dtw_distances(reduced[:, :, k].T) for k in range(f)], axis=0)
    with np.errstate(divide="ignore"):
        similarity = np.where(distance > 0, 1.0 / distance, 0.0)
    off_diagonal = ~np.eye(n, dtype=bool)
    if similarity[off_diagonal].max() > 0:
        similarity = similarity / similarity[off_diagonal].max()
    combined = similarity + (adjacency if adjacency is not None else 0.0)
    threshold = np.percentile(combined[off_diagonal], 100 - top_percent)
    graph = ((combined >= threshold) & off_diagonal).astype(np.float64)
    np.fill_diagonal(graph, 1.0)
    return graph


def _glstagat_module(n_nodes, n_features, horizon, graph, d_model, n_blocks, n_heads, t_layers, t_ff, dropout):
    import torch
    from torch import nn

    from ntf.model.layers import sinusoidal_encoding

    blocked = torch.as_tensor(graph == 0)

    class GraphAttention(nn.Module):
        """Multi-head GAT over A_ST at every time step: (B, L, N, d) -> same."""

        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(d_model, d_model, bias=False)
            self.src = nn.Parameter(torch.randn(n_heads, d_model // n_heads) * 0.1)
            self.dst = nn.Parameter(torch.randn(n_heads, d_model // n_heads) * 0.1)
            self.out = nn.Linear(d_model, d_model)
            self.register_buffer("blocked", blocked)

        def forward(self, x):
            b, length, n, _ = x.shape
            h = self.proj(x).view(b, length, n, n_heads, -1)
            scores = (h * self.dst).sum(-1)[:, :, :, None] + (h * self.src).sum(-1)[:, :, None]  # (B,L,N,N,heads)
            scores = torch.nn.functional.leaky_relu(scores, 0.2).masked_fill(self.blocked[None, None, :, :, None],
                                                                             float("-inf"))
            weights = torch.softmax(scores, dim=3)
            out = torch.einsum("blnmh,blmhd->blnhd", weights, h).reshape(b, length, n, d_model)
            return torch.relu(self.out(out))

    class NodeNorm(nn.Module):
        """Normalize each node over time and features, then a learnable per-node scale and shift."""

        def __init__(self):
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(n_nodes, 1))
            self.beta = nn.Parameter(torch.zeros(n_nodes, 1))

        def forward(self, x):  # (B, L, N, d)
            mean = x.mean(dim=(1, 3), keepdim=True)
            std = x.std(dim=(1, 3), keepdim=True) + 1e-5
            return (x - mean) / std * self.gamma + self.beta

    class Module(nn.Module):
        def __init__(self):
            super().__init__()
            self.ff = nn.ModuleList(nn.Linear(n_features if i == 0 else d_model, d_model) for i in range(n_blocks))
            self.gat = nn.ModuleList(GraphAttention() for _ in range(n_blocks))
            self.norm = nn.ModuleList(NodeNorm() for _ in range(n_blocks))
            self.pool = nn.Parameter(torch.full((n_nodes,), 1.0 / n_nodes))

            def encoder():
                layer = nn.TransformerEncoderLayer(d_model, n_heads, t_ff, dropout, batch_first=True)
                return nn.TransformerEncoder(layer, t_layers, enable_nested_tensor=False)

            self.local_temporal, self.global_temporal = encoder(), encoder()
            self.predict_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.head = nn.Linear(d_model, n_features)

        def forward(self, x):  # (B, L, N, F) -> (B, H, N, F)
            b, length, n, _ = x.shape
            h, skip = x, 0
            for ff, gat, norm in zip(self.ff, self.gat, self.norm):
                h = torch.relu(ff(h))
                h = norm(h + gat(h))
                skip = skip + h
            positions = sinusoidal_encoding(length, d_model, x.device)
            local = self.local_temporal(skip.permute(0, 2, 1, 3).reshape(b * n, length, d_model) + positions)
            pooled = torch.einsum("blnd,n->bld", skip, self.pool)
            global_ = self.global_temporal(pooled + positions)  # (B, L, d)
            g = local.view(b, n, length, d_model) + global_[:, None]
            g = g.reshape(b * n, length, d_model)
            outputs = []
            for _ in range(horizon):
                step, _ = self.predict_attention(g[:, -1:], g, g, need_weights=False)
                g = torch.cat([g, step], dim=1)
                outputs.append(self.head(step[:, 0]))
            return torch.stack(outputs, dim=1).view(b, n, horizon, -1).permute(0, 2, 1, 3)

    return Module()


class GLSTaGATGravity(TorchForecastingModel):
    """GLSTaGAT on per-router [outgoing, incoming] totals, rebuilt into OD matrices by the gravity model. Real OD
    matrices only (``Graph.is_links`` must be False)."""

    def __init__(self, context_length: int, steps: int = 1, *, d_model: int = 64, n_blocks: int = 2, n_heads: int = 4,
                 transformer_layers: int = 2, transformer_ff: int = 128, dropout: float = 0.1,
                 top_percent: float = 50.0, dtw_points: int = 192, scaler: str = "log_standard", loss: str = "huber",
                 lr: float = 1e-3, batch_size: int = 32, max_epochs: int = 100, patience: int = 10, **kwargs):
        super().__init__(context_length, steps, scaler=scaler, loss=loss, lr=lr, batch_size=batch_size,
                         max_epochs=max_epochs, patience=patience, **kwargs)
        self.d_model, self.n_blocks, self.n_heads = d_model, n_blocks, n_heads
        self.transformer_layers, self.transformer_ff, self.dropout = transformer_layers, transformer_ff, dropout
        self.top_percent, self.dtw_points = top_percent, dtw_points
        self.st_graph: np.ndarray | None = None  # A_ST, (N, N)

    def _train(self, train: np.ndarray, val: np.ndarray) -> None:
        if self.graph.is_links:
            raise ValueError("GLSTaGATGravity rebuilds OD matrices with the gravity model; it cannot forecast a link "
                             "matrix.")
        self._fit_arrays(od_to_nodes(train), od_to_nodes(val), mask=None)

    def _predict(self, context: np.ndarray) -> np.ndarray:
        return gravity_recompose(self._predict_arrays(od_to_nodes(context)))

    def prepare(self, train: np.ndarray) -> None:  # train: (T, N, 2) router totals
        self.st_graph = spatio_temporal_graph(self.scaler.transform(train), self.graph.adjacency.astype(float),
                                              self.top_percent, self.dtw_points)
        if self.verbose:
            n = train.shape[1]
            print(f"  [{type(self).__name__}] A_ST keeps {int(self.st_graph.sum()) - n} of {n * (n - 1)} directed "
                  "router pairs")

    def build_module(self, train: np.ndarray):
        return _glstagat_module(train.shape[1], train.shape[2], self.steps, self.st_graph, self.d_model,
                                self.n_blocks, self.n_heads, self.transformer_layers, self.transformer_ff,
                                self.dropout)
