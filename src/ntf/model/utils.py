# Collection of helpers (device choice, per-series scaling, 
# and reshaping matrices) used by several forecasting models

from __future__ import annotations

import numpy as np


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def series_index(n_nodes: int, link_mask: np.ndarray | None) -> np.ndarray:
    """
    Return all the indices as a flat array (row-major over N x N)
    of the matrix that a model should forecast.
    """
    if link_mask is None:
        return np.arange(n_nodes * n_nodes)
    return np.flatnonzero(np.asarray(link_mask).ravel())


def select_rows(windows: np.ndarray, index: np.ndarray) -> np.ndarray:
    """
    (B, L, N, N) -> (B * S, L): one row per window and selected series.
    """
    b, length = windows.shape[:2]
    return windows.reshape(b, length, -1)[:, :, index].transpose(0, 2, 1).reshape(-1, length)


def scatter_rows(rows: np.ndarray, batch: int, index: np.ndarray, n_nodes: int) -> np.ndarray:
    """
    (B * S, H) -> (B, H, N, N), the inverse of `select_rows`; zero outside the selected series.
    """
    horizon = rows.shape[1]
    out = np.zeros((batch, horizon, n_nodes * n_nodes))
    out[:, :, index] = rows.reshape(batch, len(index), horizon).transpose(0, 2, 1)
    return out.reshape(batch, horizon, n_nodes, n_nodes)


def evenly_spaced(n_available: int, n_wanted: int) -> np.ndarray:
    """
    Indices of up to ``n_wanted`` evenly spaced positions in range(n_available).
    """
    if n_available <= 0:
        return np.array([], dtype=int)
    return np.unique(np.linspace(0, n_available - 1, num=min(n_wanted, n_available)).round().astype(int))


def od_to_nodes(od: np.ndarray) -> np.ndarray:
    """
    (..., N, N) OD matrices -> (..., N, 2) per-node [outgoing, incoming] totals (row and column sums).
    """
    return np.stack([od.sum(axis=-1), od.sum(axis=-2)], axis=-1)


def gravity_recompose(nodes: np.ndarray) -> np.ndarray:
    """
    (..., N, 2) [outgoing, incoming] totals -> (..., N, N) gravity OD matrices, T_ij = out_i * in_j / total.

    Both marginals are rescaled to their common mean total first, so the matrix reproduces the outgoing and incoming
    shares exactly.
    Used by GLSTaGATGravity model.
    """
    out = np.clip(nodes[..., 0], 0.0, None)
    inc = np.clip(nodes[..., 1], 0.0, None)
    out_total = out.sum(axis=-1, keepdims=True)
    in_total = inc.sum(axis=-1, keepdims=True)
    total = 0.5 * (out_total + in_total)
    with np.errstate(divide='ignore', invalid='ignore'):
        out_share = np.where(out_total > 0, out / out_total, 0.0)
        in_share = np.where(in_total > 0, inc / in_total, 0.0)
    return total[..., None] * out_share[..., :, None] * in_share[..., None, :]


class SeriesScaler:
    """
    Per-series scaling fit on training values (T, *S); transforms any (..., *S) array.

    ``minmax`` maps each series' training range to [0, 1]. ``log_standard`` takes log1p of non-negative traffic and
    standardizes it. ``log`` only takes log1p. ``standard`` only standardizes. ``none`` is the identity.

    A series that is constant over the whole training split (e.g. an OD pair that never carries traffic) is forecast
    as that constant by `inverse`, whatever the model outputs. Without this, the fallback scale of 1 turns a small
    output on such a cell into a large forecast: on SWITCH's OD matrix, where about a quarter of the cells are zero
    throughout training, ODformer's forecasts on those cells alone made up over 90% of its OD error.
    """

    METHODS = ('minmax', 'log_standard', 'log', 'standard', 'none')

    def __init__(self, method: str = 'log_standard'):
        if method not in self.METHODS:
            raise ValueError(f'Unknown scaling {method!r}; use one of {self.METHODS}.')
        self.method = method
        self.shift = self.scale = None
        self.constant = self.constant_value = None

    def fit(self, values: np.ndarray) -> SeriesScaler:
        base = self._pre(values)
        if self.method == 'minmax':
            self.shift = np.nanmin(base, axis=0)
            span = np.nanmax(base, axis=0) - self.shift
        else:
            self.shift = np.nanmean(base, axis=0)
            span = np.nanstd(base, axis=0)
        spread = np.nanstd(base, axis=0) if self.method == 'minmax' else span
        self.constant = ~(np.isfinite(spread) & (spread > 1e-12))
        self.constant_value = np.where(self.constant, np.nan_to_num(np.nanmean(values, axis=0)), 0.0)
        if self.method in ('none', 'log'):
            self.shift, span = np.zeros_like(self.shift), np.ones_like(span)
        self.scale = np.where(np.isfinite(span) & (span > 1e-12), span, 1.0)
        self.shift = np.nan_to_num(self.shift)
        return self

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (self._pre(values) - self.shift) / self.scale

    def inverse(self, values: np.ndarray) -> np.ndarray:
        base = values * self.scale + self.shift
        # The log methods transform traffic clipped at 0, so their inverse maps back into [0, inf) (as exp does for the
        # natural log of the papers); expm1 of a negative output would be a negative forecast.
        out = np.expm1(np.clip(base, 0.0, 700.0)) if self.method in ("log_standard", "log") else base
        constant = getattr(self, 'constant', None)  # None for scalers saved before the guard existed
        return out if constant is None else np.where(constant, self.constant_value, out)

    def _pre(self, values):
        return np.log1p(np.clip(values, 0.0, None)) if self.method in ("log_standard", "log") else values
