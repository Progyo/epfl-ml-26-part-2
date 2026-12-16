"""
Forecast scores on measured link loads, the scale every representation is judged on (plan: "forecasts in both
representations are scored on measured link loads, by routing OD forecasts onto the topology with all links on").

A link-matrix forecast is split over parallel links by capacity (as `from_link_matrix` and the RL observation do); an
OD forecast is routed with the all-on routing matrix. Points whose measured load was imputed during cleaning, or is
missing, are left out.

WAPE, MAE, RMSE and SMAPE are symmetric, as in the literature the models come from: they charge an under-forecast as
much as an over-forecast. For link sleeping an under-forecast is the costly error (a link put to sleep for traffic
that then arrives congests the rest), so `scores` also reports asymmetric ones on the same points:
  under_wape / over_wape  the shortfall / the excess, in % of the traffic (they add up to WAPE)
  under_share             % of points forecast below the measured load
  wql_90, wql_95          weighted quantile loss in %, 200 * sum(pinball_q(actual - forecast)) / sum(|actual|): an
                          under-forecast costs q / (1 - q) times an over-forecast (9x at q = 0.9, 19x at 0.95); at
                          q = 0.5 it equals WAPE, the score of a median forecast
"""
import numpy as np
import pandas as pd

from ntf.data.graph import Graph


def link_index(links: pd.DataFrame, graph: Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row and column of every directed link in the (N, N) matrix, and its capacity share among parallel links."""
    index = {name: k for k, name in enumerate(graph.nodes)}
    i, j = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()
    share = (links.capacity_gbps / links.groupby(["src", "dst"]).capacity_gbps.transform("sum")).to_numpy()
    return i, j, share


def to_link_loads(forecast: np.ndarray, graph: Graph, links: pd.DataFrame, routing=None) -> np.ndarray:
    """(..., N, N) forecasts -> (..., E) loads per directed link in `links` order (Gbit/s)."""
    lead, n = forecast.shape[:-2], forecast.shape[-1]
    if graph.is_links:
        i, j, share = link_index(links, graph)
        return forecast[..., i, j] * share
    if routing is None:
        raise ValueError("An OD forecast needs the routing matrix (links x pairs) to become link loads.")
    flat = forecast.reshape(-1, n * n)
    return np.asarray((routing @ flat.T).T).reshape(*lead, -1)


def scores(predicted: np.ndarray, actual: np.ndarray, valid: np.ndarray) -> dict:
    """
    predicted, actual: (W, H, E) link loads; valid: (W, H, E) bool. WAPE in %, over all horizons and per horizon;
    MAE and RMSE in Gbit/s; SMAPE in % (as GLSTaGAT reports it, over the points where forecast or truth is nonzero).
    """
    valid = valid & np.isfinite(actual) & np.isfinite(predicted)
    error = np.where(valid, predicted - actual, 0.0)
    level = np.where(valid, np.abs(actual), 0.0)
    count = valid.sum()
    per_horizon = 100 * np.abs(error).sum(axis=(0, 2)) / np.maximum(level.sum(axis=(0, 2)), 1e-12)
    total = max(level.sum(), 1e-12)
    shortfall = np.maximum(-error, 0.0)  # actual above the forecast
    excess = np.maximum(error, 0.0)
    return {
        "wape": float(100 * np.abs(error).sum() / max(level.sum(), 1e-12)),
        "wape_first_step": float(per_horizon[0]),
        "wape_per_step": [round(float(v), 4) for v in per_horizon],
        "mae_gbps": float(np.abs(error).sum() / max(count, 1)),
        "rmse_gbps": float(np.sqrt((error ** 2).sum() / max(count, 1))),
        "smape": smape(predicted, actual, valid),
        "points": int(count),
        "under_wape": float(100 * shortfall.sum() / total),
        "over_wape": float(100 * excess.sum() / total),
        "under_wape_per_step": [round(float(v), 4) for v in
                                100 * shortfall.sum(axis=(0, 2)) / np.maximum(level.sum(axis=(0, 2)), 1e-12)],
        "under_share": float(100 * ((error < 0) & valid).sum() / max(count, 1)),
        **{f"wql_{round(100 * q)}": weighted_quantile_loss(shortfall, excess, level, q) for q in ASYMMETRIC_QUANTILES},
    }


ASYMMETRIC_QUANTILES = (0.9, 0.95)


def weighted_quantile_loss(shortfall: np.ndarray, excess: np.ndarray, level: np.ndarray, q: float) -> float:
    """200 * sum of pinball_q / sum |actual|, in %: shortfalls weigh q, excesses 1 - q (WAPE at q = 0.5)."""
    return float(200 * (q * shortfall.sum() + (1 - q) * excess.sum()) / max(level.sum(), 1e-12))


def smape(predicted: np.ndarray, actual: np.ndarray, valid: np.ndarray) -> float:
    """Symmetric MAPE in %: mean of 2|p - a| / (|p| + |a|) over valid points, leaving out those where both are 0."""
    sums = SmapeSum()
    sums.add(predicted, actual, valid)
    return sums.value()


class SmapeSum:
    """Running sums for MAE, RMSE and SMAPE over batches (OD matrices are scored a batch of windows at a time)."""

    def __init__(self):
        self.abs_error = self.sq_error = self.ratio = 0.0
        self.points = self.ratio_points = 0

    def add(self, predicted: np.ndarray, actual: np.ndarray, valid: np.ndarray | None = None) -> None:
        ok = np.isfinite(predicted) & np.isfinite(actual)
        if valid is not None:
            ok &= valid
        error = np.where(ok, predicted - actual, 0.0)
        denominator = np.where(ok, np.abs(predicted) + np.abs(actual), 0.0)
        nonzero = denominator > 0
        self.abs_error += float(np.abs(error).sum())
        self.sq_error += float((error ** 2).sum())
        self.points += int(ok.sum())
        self.ratio += float((2 * np.abs(error[nonzero]) / denominator[nonzero]).sum())
        self.ratio_points += int(nonzero.sum())

    def value(self) -> float:
        return float(100 * self.ratio / max(self.ratio_points, 1))

    def mae(self) -> float:
        return float(self.abs_error / max(self.points, 1))

    def rmse(self) -> float:
        return float(np.sqrt(self.sq_error / max(self.points, 1)))
