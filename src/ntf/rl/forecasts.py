"""The forecasts the SWITCH link-sleep controllers observe (ntf.rl.train --forecasts), precomputed once for every
5-minute step of data/isp/switch, as (T, k, E) float32 link loads in Gbit/s at demand scale 1 (link order of the
simulator), row t made after step t for what comes after it, NaN before FROM (2024-02-05, where the RL runs start).
Chronos-2 is used zero-shot, as in the forecasting study (ntf.evaluation.forecasting), so nothing is trained and
nothing leaks into the RL splits.

    python -m ntf.rl.forecasts 5min      # switch-5min-link-chronos-k3-from2024-02-05-q<level>.npy, k = 3
    python -m ntf.rl.forecasts segments  # switch-1h-... and switch-1d-link-chronos-k1-from2024-02-05-q<level>.npy
    python -m ntf.rl.forecasts oracle    # switch-5min+1h+1d-link-oracle-from2024-02-05.npy, k = 5

5min:     the study's 5-minute Chronos-2 forecaster (context one day, 288 steps; horizon one hour, of which the first
          three steps are kept): t+1, t+2, t+3.
segments: the study's 60-minute Chronos-2 forecaster (context 24 hourly blocks: clock-aligned UTC hours, means of their
          5-minute values, ntf.data.granularity).
          1h: row t holds the forecast of the clock hour containing step t+1, made from the blocks before it (rows
              14:55 .. 15:50 hold the forecast of 15:00-16:00, made from the blocks up to 14:00-14:55).
          1d: row t holds the mean of the 24 hourly forecasts of the local (Europe/Zurich) day containing step t+1,
              made from the block before that day's midnight (handed over at 23:55 local). For an upper quantile level
              this is the mean of the levels, not the level of the mean: the more conservative of the two.
oracle:   what actually happened, in the layout of the three files above joined: the data's link loads at t+1, t+2,
          t+3, the mean of the clock hour containing t+1 and the mean of the local day containing t+1 (means over the
          hour's or day's 5-minute steps; past the last step the last value is repeated). Perfect forecasts of what
          Chronos forecasts: the upper bound of what forecasts can add.

The Chronos files come at the quantile levels 0.5, 0.8, 0.9 and 0.95, all from one pass. The controllers use q0.9
(and q0.5 for comparison).
"""
import os

# Cap Apple-silicon GPU memory before torch loads (GPU memory is system memory there).
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments" / "rl_runs" / "forecasts"
FROM = "2024-02-05"
TZ = "Europe/Zurich"
LEVELS = [0.5, 0.8, 0.9, 0.95]


def chronos_file(resolution: str, level: float) -> Path:
    """The Chronos forecasts at `resolution` (5min, 1h, 1d) and quantile `level`."""
    k = 3 if resolution == "5min" else 1
    return OUT / f"switch-{resolution}-link-chronos-k{k}-from{FROM}-q{round(100 * level)}.npy"


ORACLE = OUT / f"switch-5min+1h+1d-link-oracle-from{FROM}.npy"


def resolve(entry) -> list[Path]:
    """
    The forecast files of a run's config.json "forecasts": a list of files (ntf.rl.train), "None", or one file. Runs
    trained before --forecasts took several files name the three Chronos files joined in one file,
    switch-5min+1h+1d-link-chronos-from<date>-q<level>.npy, which is the three files of chronos_file in that order.
    """
    if entry in (None, "None"):
        return []
    files = [Path(f) for f in entry] if isinstance(entry, list) else [Path(entry)]
    files = [f if f.is_absolute() else ROOT / f for f in files]
    for f in [f for f in files if "5min+1h+1d-link-chronos" in f.name and not f.exists()]:
        level = float(f.stem.rsplit("-q", 1)[1]) / 100
        at = files.index(f)
        files[at:at + 1] = [chronos_file(r, level) for r in ("5min", "1h", "1d")]
    return files


def load_forecasts(files: list[Path] | None, scale: float) -> np.ndarray | None:
    """
    The forecast files joined along their second axis (rows per step: the first file's, then the next one's ...),
    multiplied by the demand scale `scale`. Forecasts are made once at scale 1 and scaled, as Chronos-2's forecasts
    scale with their input.
    """
    if not files:
        return None
    return np.concatenate([np.load(f) for f in files], axis=1) * np.float32(scale)


def save(path: Path, forecasts: np.ndarray, about: dict) -> None:
    from ntf.evaluation.forecasting import provenance

    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, forecasts)
    about = {**about, "shape": list(forecasts.shape), "from_date": FROM, "unit": "Gbit/s at scale 1",
             "provenance": provenance()}
    path.with_suffix(".json").write_text(json.dumps(about, indent=1))
    print(f"wrote {path.relative_to(ROOT)} {forecasts.shape}", flush=True)


def forecast_at(model, series, data, graph, origins: np.ndarray, k: int, batch: int) -> dict[float, np.ndarray]:
    """{level: (len(origins), k, E)}: the first k steps forecast from the context ending at each origin (inclusive), as
    link loads."""
    from ntf.evaluation.metrics import to_link_loads

    context = model.context_length
    out = {q: np.empty((len(origins), k, len(data.links)), np.float32) for q in LEVELS}
    began = time.perf_counter()
    for b in range(0, len(origins), batch):
        at = origins[b:b + batch]
        contexts = np.stack([series[t - context + 1:t + 1] for t in at])
        for q, f in model.predict_quantiles(contexts, LEVELS).items():
            out[q][b:b + len(at)] = to_link_loads(f[:, :k], graph, data.links, None)
        if b // batch % 20 == 0:
            print(f"  {b + len(at)} of {len(origins)} forecasts, {time.perf_counter() - began:.0f} s", flush=True)
    return out


def chronos(context: int, steps: int, series, graph, device: str | None):
    """Chronos-2 zero-shot, as ntf.evaluation.forecasting builds it."""
    from ntf.model.chronos import ChronosForecastingModel

    model = ChronosForecastingModel(context, steps, device=device)
    need = context + steps
    model.train(series[:need], series[need:2 * need], graph)  # sets the graph and loads Chronos; learns nothing
    return model


def five_minute(device: str | None) -> None:
    from ntf.evaluation.forecasting import context_and_horizon, load_series

    series, data, graph, _ = load_series("switch", 5, "link")
    model = chronos(*context_and_horizon(5, "chronos"), series, graph, device)  # 288 steps in, 12 out
    index = data.loads.index
    rows = np.arange(max(int(index.searchsorted(pd.Timestamp(FROM, tz=index.tz))), model.context_length - 1),
                     len(series))
    for q, f in forecast_at(model, series, data, graph, rows, 3, batch=32).items():
        result = np.full((len(series), 3, len(data.links)), np.nan, np.float32)
        result[rows] = f
        save(chronos_file("5min", q), result, {"model": "chronos", "minutes": 5, "context": model.context_length,
                                               "quantile": q, "rule": "row t: the forecast of t+1, t+2, t+3"})


def segments(device: str | None) -> None:
    from ntf.evaluation.forecasting import context_and_horizon, load_series

    series, data, graph, _ = load_series("switch", 60, "link")
    context, _ = context_and_horizon(60, "chronos")  # 24 hourly blocks
    hours = data.loads.index  # hourly block starts, UTC
    if not (hours[1:] - hours[:-1] == pd.Timedelta(hours=1)).all():
        raise AssertionError("hourly blocks are not contiguous")
    rows5 = pd.read_parquet(ROOT / "data/isp/switch_loads.parquet").index  # the simulator's 5-minute rows
    first = int(rows5.searchsorted(pd.Timestamp(FROM, tz=rows5.tz)))
    after = rows5 + pd.Timedelta(minutes=5)  # the step each row's decision is for
    for name, steps in (("1h", 1), ("1d", 24)):
        if name == "1h":  # row t -> the block containing t+1, forecast from the block before it
            origin = hours.get_indexer(after.floor("1h") - pd.Timedelta(hours=1))
        else:  # row t -> the local day containing t+1, forecast from the block before its local midnight
            origin = hours.get_indexer(after.tz_convert(TZ).floor("D").tz_convert("UTC") - pd.Timedelta(hours=1))
        valid = (np.arange(len(rows5)) >= first) & (origin >= context - 1)
        if not valid[first:].all():
            raise AssertionError(f"{name}: rows from {FROM} lack a forecast origin")
        unique, inverse = np.unique(origin[valid], return_inverse=True)
        print(f"{name}: {len(unique)} forecast origins, {steps} steps each", flush=True)
        model = chronos(context, steps, series, graph, device)
        for q, f in forecast_at(model, series, data, graph, unique, steps, batch=16).items():
            result = np.full((len(rows5), 1, f.shape[2]), np.nan, np.float32)
            result[valid, 0] = f.mean(axis=1)[inverse]  # the hour itself, or the mean of the day's 24 hours
            rule = ("row t: the clock hour (UTC) containing step t+1" if name == "1h" else
                    f"row t: mean of the 24 hourly forecasts of the local ({TZ}) day containing step t+1, made from "
                    "the block before that day's midnight")
            save(chronos_file(name, q), result, {"model": "chronos", "minutes": 60, "context": context,
                                                 "steps_forecast": steps, "quantile": q, "rule": rule})


def oracle() -> None:
    from ntf.rl.environment import isp_data

    data, _ = isp_data(str(ROOT / "data/isp/switch"))
    loads = data.loads[data.links.link].astype(np.float64)  # Gbit/s, link order of the simulator and the forecasts
    L, T, idx = loads.to_numpy(), len(loads), loads.index
    first = int(idx.searchsorted(pd.Timestamp(FROM, tz=idx.tz)))
    after = idx + pd.Timedelta(minutes=5)  # the step each row's decision is for
    out = np.full((T, 5, L.shape[1]), np.nan, np.float32)
    for k in range(3):  # the next three 5-minute steps
        out[:, k] = L[np.minimum(np.arange(T) + k + 1, T - 1)]
    out[:, 3] = loads.groupby(idx.floor("1h")).mean().reindex(after.floor("1h"), method="ffill").to_numpy()
    day = loads.groupby(idx.tz_convert(TZ).floor("D")).mean()
    out[:, 4] = day.reindex(after.tz_convert(TZ).floor("D"), method="ffill").to_numpy()
    out[:first] = np.nan
    save(ORACLE, out, {"model": "oracle", "rows_of_axis_1": [
        "5min t+1", "5min t+2", "5min t+3", "1h: clock hour (UTC) containing t+1",
        f"1d: local ({TZ}) day containing t+1"], "rule": "the data's all-on link loads (data.loads) that happened"})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["5min", "segments", "oracle"])
    p.add_argument("--device", default=None, help="torch device for Chronos (default: cuda, else mps, else cpu)")
    a = p.parse_args(argv)
    if a.what == "5min":
        five_minute(a.device)
    elif a.what == "segments":
        segments(a.device)
    else:
        oracle()


if __name__ == "__main__":
    main()
