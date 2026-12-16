"""
Coarser time steps for the granularity study: 5-minute data averaged into 10- or 60-minute steps.

Link loads and OD matrices are both averaged over each block (the plan: OD matrices are the mean of the 5-minute ones,
not a new tomogravity run; routing is linear, so they still match the averaged loads). A block is imputed if any of
its 5-minute values was imputed, so metrics that skip imputed points stay conservative. Blocks are aligned to the
clock (10-minute blocks start at :00, :10, ...; hourly blocks on the hour), and only full blocks are kept: the partial
blocks at the two ends of the series are dropped. Calendar features are those of the first 5-minute step of a block.

`coarsen` works on a NetworkData; `coarsen_values` on a (T, ...) array such as the memory-mapped OD matrix of
`ntf.rl.environment.isp_data`, a chunk at a time. Both use the same blocks (`blocks`).
"""
import numpy as np
import pandas as pd

from ntf.data.dataset import NetworkData

BASE_MINUTES = 5


def blocks(index: pd.DatetimeIndex, minutes: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Start time and first 5-minute position of every full block of `minutes` in `index` (5-minute, sorted)."""
    if minutes % BASE_MINUTES or minutes < BASE_MINUTES:
        raise ValueError(f"minutes must be a multiple of {BASE_MINUTES}, got {minutes}")
    if len(index) > 1 and index[1] - index[0] != pd.Timedelta(minutes=BASE_MINUTES):
        raise ValueError(f"expected {BASE_MINUTES}-minute steps, got {index[1] - index[0]}")
    per_block = minutes // BASE_MINUTES
    key = index.floor(f"{minutes}min")
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    sizes = np.diff(np.r_[starts, len(index)])
    # Full: per_block members, consecutive in time (no gap in the 5-minute index inside the block).
    span = index[np.minimum(starts + per_block - 1, len(index) - 1)] - index[starts]
    full = (sizes == per_block) & (span == pd.Timedelta(minutes=minutes - BASE_MINUTES))
    return pd.DatetimeIndex(key[starts[full]]), starts[full]


def coarsen(data: NetworkData, minutes: int) -> NetworkData:
    """`data` (5-minute steps) averaged into steps of `minutes`; returns `data` itself for 5."""
    if minutes == BASE_MINUTES:
        return data
    index, first = blocks(data.loads.index, minutes)
    per_block = minutes // BASE_MINUTES

    def mean(frame: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(coarsen_values(frame.to_numpy(dtype=float), data.loads.index, minutes),
                            index=index, columns=frame.columns)

    imputed = data.imputed.reindex(index=data.loads.index, columns=data.loads.columns, fill_value=False)
    flags = imputed.to_numpy(dtype=bool)
    any_imputed = np.stack([flags[p:p + per_block].any(axis=0) for p in first]) if len(first) else flags[:0]
    calendar = data.calendar.iloc[first].set_axis(index)
    od = mean(data.od) if len(data.od.columns) else pd.DataFrame(index=index)
    return NetworkData(mean(data.loads), pd.DataFrame(any_imputed, index=index, columns=imputed.columns),
                       data.links, calendar, od)


def coarsen_values(values: np.ndarray, index: pd.DatetimeIndex, minutes: int, chunk: int = 256) -> np.ndarray:
    """(T, ...) 5-minute values -> (blocks, ...) block means, float64; read `chunk` blocks at a time (memory maps)."""
    if minutes == BASE_MINUTES:
        return np.asarray(values, dtype=float)
    _, first = blocks(index, minutes)
    per_block = minutes // BASE_MINUTES
    out = np.empty((len(first),) + values.shape[1:], dtype=float)
    for k in range(0, len(first), chunk):
        at = first[k:k + chunk]
        rows = (at[:, None] + np.arange(per_block)).ravel()
        out[k:k + len(at)] = np.asarray(values[rows], dtype=float).reshape(len(at), per_block, *values.shape[1:]) \
            .mean(axis=1)
    return out
