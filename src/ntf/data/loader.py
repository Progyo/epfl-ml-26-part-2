"""Shared cleaning for traffic time series"""
import numpy as np
import pandas as pd


def clean(df, train_end, period, max_interp=3, drop_ratio=1 / 3):
    df = df.copy()
    pos = np.arange(len(df)) % period
    is_train = np.asarray(df.index < train_end)
    total = df.sum(axis=1, min_count=1)
    expected = pd.concat([total.shift(k * period) for k in range(1, 5)], axis=1).median(axis=1)
    df[(total < drop_ratio * expected).to_numpy()] = np.nan

    na = df.isna()
    inside = df.ffill().notna() & df.bfill().notna()
    gap_len = na.apply(lambda s: s.groupby((~s).cumsum()).transform("sum"))
    profile = df[is_train].groupby(pos[is_train]).median()
    seasonal = profile.reindex(pos).set_axis(df.index)
    filled = df.interpolate(limit_area="inside").where(gap_len <= max_interp, seasonal)
    mask = na & inside
    return df.where(~na, filled.where(inside, 0)).fillna(0), mask
