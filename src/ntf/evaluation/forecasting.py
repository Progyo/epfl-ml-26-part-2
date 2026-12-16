"""
Train and score one forecaster of the forecasting study: one model, one network, one time granularity, one
representation (the link-load matrix or the OD matrix).

    python -m ntf.evaluation.forecasting --network switch --minutes 5 --form link --model mpgcn --then-test
    python -m ntf.evaluation.forecasting --network switch --minutes 5 --form link --model mpgcn --split test

The study's runs, with their exact options, are listed by `python main.py forecast list` (ntf.jobs).

Splits are fixed dates. SWITCH: train on block A up to 29 Jan 2024, validate on 29 Jan - 4 Feb; test is block C,
from 4 Mar. SURF: train up to 8 Apr 2024, validate on 8 Apr, test from 9 Apr. A window's context may reach back into
the previous split; its targets never leave their own split. Scaling statistics are fit on the training split only.

The horizon is one hour: 12 / 6 / 1 steps at 5 / 10 / 60 minutes. The trained models take the input length of their
paper, in steps (PAPER_CONTEXT): GRU 10, GLSTaGAT 12, MPGCN 7, ODformer 96. The training-free models (persistence,
seasonal naive, Chronos, TTM) take one day: 288 / 144 / 24 steps (TTM-R2 needs at least 52, so 52 at 60 minutes).
`--context` overrides the input length.

Scores are on measured link loads (ntf.evaluation.metrics), over `--val-windows` windows evenly spaced in the split:
WAPE, MAE, RMSE and SMAPE, and the asymmetric scores that weigh under-forecasts more (under / over WAPE, share of
under-forecasts, weighted quantile losses); OD runs also get WAPE, MAE, RMSE and SMAPE on the OD cells (Gbit/s), the
papers' metrics. `--then-test` scores the test split right after validation; every choice is made on validation
scores only. With `--quantiles` (Chronos-2), a second pass over the same test windows scores those quantile levels of
the forecast too, all from one pass of the model (the median is the run's own forecast). `--split test` scores a
finished run's saved model on the test split again (score.json, compared with its test.json).

Writes experiments/forecast_runs/<network>/<minutes>min/<form>/<model>/ (experiments/ is gitignored):
  result.json  configuration, commit, package versions, device, training history and how training stopped,
               validation scores; status 'ok', 'failed' or 'oom' (with the traceback), so a job list keeps going and
               every failure stays on record
  model.pt     trained models only: torch.save of the whole model (load with `load_model`)
  test.json    with --then-test: the test scores ("test") and, with --quantiles, each level's ("quantiles")
  score.json   with --split test
Trained models stop at --max-minutes of training (wall clock, for the schedule) unless early stopping or --max-steps
ends them first; result.json records the optimizer steps taken, so a run can be repeated exactly with --max-steps.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "experiments" / "forecast_runs"

SPLITS = {
    "switch": {"train": (None, "2024-01-29"), "val": ("2024-01-29", "2024-02-05"), "test": ("2024-03-04", None)},
    "surf": {"train": (None, "2024-04-08"), "val": ("2024-04-08", "2024-04-09"), "test": ("2024-04-09", None)},
}

MODELS = ("persistence", "seasonal_naive", "chronos", "ttm", "gru", "mpgcn", "glstagat", "odformer")
TRAINED = ("ttm", "gru", "mpgcn", "glstagat", "odformer")
TTM_MIN_CONTEXT = 52
# Input length in steps of the trained models, as in each paper or its replication: GRU 10 previous traffic matrices
# (Cash & Wyglinski, arXiv:2509.15072, §V), GLSTaGAT tau = 12 (arXiv:2505.07034, §V), MPGCN obs_len 7
# (github.com/underdoc-wang/MPGCN, Main.py), ODformer 96 (arXiv:2208.08218, Table 1, Abilene at 5 minutes).
PAPER_CONTEXT = {"gru": 10, "glstagat": 12, "mpgcn": 7, "odformer": 96}


def context_and_horizon(minutes: int, model: str, context: int | None = None) -> tuple[int, int]:
    """Input length (the paper's for trained models, else one day, unless `context`) and one hour of horizon."""
    horizon = max(1, 60 // minutes)
    if context is None:
        context = PAPER_CONTEXT.get(model, 24 * 60 // minutes)
    if model == "ttm":
        context = max(context, TTM_MIN_CONTEXT)
    return context, horizon


def run_dir(network: str, minutes: int, form: str, model: str, root: Path = RUNS) -> Path:
    return root / network / f"{minutes}min" / form / model


def load_network(network: str, with_od: bool):
    """The 5-minute NetworkData; without `with_od` the OD matrix is not read (3 GB for SWITCH, 7 GB for SURF).
    Abilene is for the comparison with the literature (ntf.evaluation.literature)."""
    from ntf.data.dataset import NetworkData

    if network == "abilene":
        from ntf.data.abilene import load_abilene
        return load_abilene()
    prefix = ROOT / "data" / "isp" / network
    if with_od:
        return NetworkData.load(str(prefix))
    loads = pd.read_parquet(f"{prefix}_loads.parquet")
    return NetworkData(loads, pd.read_parquet(f"{prefix}_imputed.parquet"), pd.read_csv(f"{prefix}_links.csv"),
                       pd.read_parquet(f"{prefix}_calendar.parquet"), pd.DataFrame(index=loads.index))


def split_bounds(index: pd.DatetimeIndex, network: str, split: str) -> tuple[int, int]:
    """[first, last) positions of `split` in `index`."""
    lo, hi = SPLITS[network][split]
    first = 0 if lo is None else int(index.searchsorted(pd.Timestamp(lo, tz=index.tz)))
    last = len(index) if hi is None else int(index.searchsorted(pd.Timestamp(hi, tz=index.tz)))
    return first, last


def build_model(name: str, minutes: int, a) -> "ForecastingModel":
    """The model `name` for steps of `minutes`, with the runner's options `a` (an argparse Namespace; options it
    lacks, e.g. in result.json files written before an option existed, take their defaults)."""
    def option(key):
        return getattr(a, key, None)

    context, horizon = context_and_horizon(minutes, name, option("context"))
    torch_options = dict(max_minutes=option("max_minutes"), max_steps=option("max_steps"),
                         max_steps_per_epoch=option("steps_per_epoch"),
                         max_val_windows=option("train_val_windows") or 512, device=option("device"),
                         seed=option("seed") if option("seed") is not None else 42)
    for key, target in (("micro_batch", "micro_batch_size"), ("batch", "batch_size"),
                        ("eval_batch", "eval_batch_size"), ("max_epochs", "max_epochs")):
        if option(key):
            torch_options[target] = option(key)
    if name == "persistence":
        from ntf.model.persistence import Persistence
        return Persistence(context, horizon)
    if name == "seasonal_naive":
        from ntf.model.seasonal_naive import SeasonalNaive
        return SeasonalNaive(context, horizon, period=24 * 60 // minutes)
    if name == "chronos":
        from ntf.model.chronos import ChronosForecastingModel
        return ChronosForecastingModel(context, horizon, device=option("device"))
    if name == "ttm":
        from ntf.model.ttm import TTMForecastingModel
        return TTMForecastingModel(context, horizon, finetune_fraction=0.1, freq=f"{minutes}min",
                                   device=option("device"), seed=torch_options["seed"], max_steps=option("max_steps"))
    if name == "gru":
        from ntf.model.rnn import RecurrentModel
        return RecurrentModel(context, horizon, cell="gru", mode="local", **torch_options)
    if name == "mpgcn":
        from ntf.model.mpgcn import MPGCNForecastingModel
        return MPGCNForecastingModel(context, horizon, **torch_options)
    if name == "glstagat":
        from ntf.model.glstagat import GLSTaGATGravity
        return GLSTaGATGravity(context, horizon, **torch_options)
    if name == "odformer":
        from ntf.model.odformer import ODformer
        return ODformer(context, horizon, **torch_options)
    raise ValueError(f"unknown model {name!r}")


def load_model(path: Path, device: str | None = None):
    """A model saved by this runner, moved to `device` (default: the best available)."""
    import torch

    from ntf.model.utils import default_device

    device = device or default_device()
    model = torch.load(path, map_location=device, weights_only=False)
    if hasattr(model, "device"):
        model.device = device
    for attribute in ("module", "model"):  # TorchForecastingModel.module, TTMForecastingModel.model
        if getattr(model, attribute, None) is not None and hasattr(getattr(model, attribute), "to"):
            getattr(model, attribute).to(device)
    if getattr(model, "_loss_weight", None) is not None:
        model._loss_weight = model._loss_weight.to(device)
    return model


def provenance() -> dict:
    """Commit, package versions and hardware, for result.json."""
    import torch

    commit = os.environ.get("NTF_COMMIT")
    dirty = None
    if not commit:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout.strip()
            dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                        capture_output=True, text=True).stdout.strip())
        except (OSError, subprocess.CalledProcessError):
            commit = None
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                "torch": torch.__version__}
    for package in ("chronos", "transformers", "tsfm_public"):
        try:
            versions[package] = __import__(package).__version__
        except (ImportError, AttributeError):
            pass
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return {"commit": commit, "uncommitted_changes": dirty, "versions": versions, "gpu": gpu,
            "host": platform.node(), "argv": sys.argv}


def write_json(path: Path, content: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2, default=str))
    tmp.replace(path)


def window_starts(first: int, last: int, context: int, horizon: int, count: int) -> np.ndarray:
    """Up to `count` evenly spaced positions of a window's first target, all targets in [first, last)."""
    from ntf.model.utils import evenly_spaced

    starts = np.arange(max(first, context), last - horizon + 1)
    return starts[evenly_spaced(len(starts), count)]


def evaluate(model, series, starts, data, graph, routing, batch: int) -> dict:
    """Forecast at `starts` and score on measured link loads (and, for OD, on the OD cells)."""
    return evaluate_variants(lambda contexts: {"": model.predict(contexts)}, model.context_length, model.steps,
                             series, starts, data, graph, routing, batch)[""]


def evaluate_variants(forecast, context: int, horizon: int, series, starts, data, graph, routing,
                      batch: int) -> dict[str, dict]:
    """
    `evaluate` for several forecasts of the same windows (e.g. quantile levels of one model, `--quantiles`):
    `forecast` maps a (b, context, N, N) batch of contexts to {name: (b, horizon, N, N)}; returns {name: scores}.
    """
    from ntf.evaluation.metrics import SmapeSum, scores, to_link_loads

    links = data.links
    loads = data.loads[links.link].to_numpy(dtype=float)
    imputed = data.imputed.reindex(index=data.loads.index, columns=links.link, fill_value=False)
    imputed = imputed.fillna(True).to_numpy(dtype=bool)

    predicted, od_error, od_level, od = {}, {}, {}, {}
    started = time.perf_counter()
    for k in range(0, len(starts), batch):
        at = starts[k:k + batch]
        forecasts = forecast(np.stack([series[s - context:s] for s in at]))  # {name: (b, H, N, N)}
        actual = None if graph.is_links else np.stack([series[s:s + horizon] for s in at])
        for name, f in forecasts.items():
            predicted.setdefault(name, []).append(to_link_loads(f, graph, links, routing).astype(np.float32))
            if actual is not None:
                od_error[name] = od_error.get(name, 0.0) + np.abs(np.nan_to_num(f - actual)).sum()
                od_level[name] = od_level.get(name, 0.0) + np.abs(np.nan_to_num(actual)).sum()
                od.setdefault(name, SmapeSum()).add(f, actual)
    actual = np.stack([loads[s:s + horizon] for s in starts])
    valid = ~np.stack([imputed[s:s + horizon] for s in starts])
    seconds = round(time.perf_counter() - started, 1)
    results = {}
    for name, parts in predicted.items():
        result = scores(np.concatenate(parts), actual, valid)
        result["windows"] = int(len(starts))
        result["seconds"] = seconds
        if not graph.is_links:  # WAPE on the OD cells themselves, whose 'truth' is the tomogravity estimate
            result["od_wape"] = float(100 * od_error[name] / max(od_level[name], 1e-12))
            result.update(od_mae_gbps=od[name].mae(), od_rmse_gbps=od[name].rmse(), od_smape=od[name].value())
        results[name] = result
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", required=True, choices=["switch", "surf"])
    p.add_argument("--minutes", type=int, required=True, choices=[5, 10, 60])
    p.add_argument("--form", required=True, choices=["link", "od"])
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--split", default="val", choices=["val", "test"],
                   help="val: train, save, score on validation. test: score the saved run on the test split again "
                        "(score.json)")
    p.add_argument("--then-test", action="store_true",
                   help="after a successful validation run, also score the test split (test.json) with the model "
                        "in memory, so the machine need not be kept for the final test; choices stay on validation")
    p.add_argument("--context", type=int, default=None,
                   help="input length in steps (default: the paper's for trained models, one day for the others)")
    p.add_argument("--max-minutes", type=float, default=None, help="wall-clock training budget (trained models)")
    p.add_argument("--max-steps", type=int, default=None, help="optimizer steps budget (trained models)")
    p.add_argument("--steps-per-epoch", type=int, default=200,
                   help="optimizer steps between validations (an 'epoch' here; 0: a full pass over the training "
                        "windows); early stopping counts these")
    p.add_argument("--train-val-windows", type=int, default=512, help="validation windows used during training")
    p.add_argument("--val-windows", type=int, default=256, help="windows scored on the validation or test split")
    p.add_argument("--batch", type=int, default=None, help="training batch size (default: the model's)")
    p.add_argument("--micro-batch", type=int, default=None, help="gradient-accumulation micro-batch size")
    p.add_argument("--eval-batch", type=int, default=None, help="windows per forward pass when validating/predicting")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="validation rounds at most (default: the model's); --max-minutes usually ends training first")
    p.add_argument("--eval-memory-gb", type=float, default=1.0, help="memory for one batch of evaluation contexts")
    p.add_argument("--device", default=None, help="torch device (default: cuda, else mps, else cpu)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quantiles", type=float, nargs="+", default=None,
                   help="Chronos-2: also score these quantile levels on the test windows, from one pass")
    p.add_argument("--out", type=Path, default=None, help=f"run directory (default under {RUNS})")
    a = p.parse_args(argv)

    out = a.out or run_dir(a.network, a.minutes, a.form, a.model)
    out.mkdir(parents=True, exist_ok=True)
    result_path = out / ("result.json" if a.split == "val" else "score.json")
    record = {"network": a.network, "minutes": a.minutes, "form": a.form, "model": a.model, "split": a.split,
              "options": {k: v for k, v in vars(a).items() if k not in ("out",)}, "status": "running",
              "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    try:
        record.update(provenance())
        write_json(result_path, record)
        record.update(run(a, out))
        record["status"] = "ok"
    except Exception as error:
        import torch

        oom = isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
        record.update(status="oom" if oom else "failed", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
        print(record["traceback"], file=sys.stderr)
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    test_scores = record.pop("test_scores", None)
    quantiles = record.pop("test_quantiles", None) if a.split == "val" else None
    write_json(result_path, record)
    if test_scores is not None:
        write_json(out / "test.json", {**{k: record[k] for k in ("network", "minutes", "form", "model", "commit")},
                                       "split": "test", "status": "ok", "test": test_scores,
                                       **({"quantiles": quantiles} if quantiles else {}),
                                       "test_window": record.get("test"), "finished": record["finished"]})
    if a.split == "test" and record["status"] == "ok" and (out / "test.json").exists():
        saved = json.loads((out / "test.json").read_text())["test"]
        print("WAPE on the test split: " + f"{record['test']['wape']:.4f}, test.json {saved['wape']:.4f} "
              + ("(the same windows)" if saved.get("windows") == record["test"]["windows"] else "(other windows)"))
    print(json.dumps({k: record.get(k) for k in ("status", "val", "test", "error")}, default=str))
    return 0 if record["status"] == "ok" else 1


def load_series(network: str, minutes: int, form: str):
    """
    (series, data, graph, routing): the (T, N, N) series in Gbit/s at `minutes`, the matching NetworkData (loads,
    imputed, links, calendar; no OD), its Graph, and for the OD form the all-on routing matrix (links x pairs).
    """
    from ntf.data.granularity import coarsen, coarsen_values
    from ntf.data.graph import Graph, to_link_matrix, to_od_matrix
    from ntf.data.traffic_matrix import node_order, routing_matrix

    if form == "od" and network != "abilene":
        # The OD matrix through isp_data's memory map ((T, N, N) bit/s, routers in node_order, NaN and negatives as
        # 0, written from {prefix}_od.parquet on first use): read a chunk at a time instead of through pandas, which
        # needs over 10 GB for SWITCH's 3 GB parquet.
        from ntf.rl.environment import isp_data, router_graph

        full, od_bps = isp_data(str(ROOT / "data" / "isp" / network))
        series = coarsen_values(od_bps, full.loads.index, minutes) / 1e9  # Gbit/s, like the parquet
        data = coarsen(full, minutes)
        del full, od_bps
        routers = router_graph(data)
        graph = Graph(routers.nodes, routers.adjacency, False)
    else:
        data = coarsen(load_network(network, with_od=form == "od"), minutes)
        series, graph = (to_link_matrix(data) if form == "link" else to_od_matrix(data))
        data.od = pd.DataFrame(index=data.loads.index)  # the array above is all that is needed from here on
    routing = None if form == "link" else routing_matrix(data.links, node_order(data.links))
    return series, data, graph, routing


def run(a, out: Path) -> dict:
    import torch

    t0 = time.perf_counter()
    series, data, graph, routing = load_series(a.network, a.minutes, a.form)
    index = data.loads.index
    train_lo, train_hi = split_bounds(index, a.network, "train")
    val_lo, val_hi = split_bounds(index, a.network, "val")
    test_lo, test_hi = split_bounds(index, a.network, "test")
    if not np.isfinite(series[train_lo:val_hi]).all():
        bad = int((~np.isfinite(series[train_lo:val_hi])).sum())
        raise ValueError(f"{bad} missing values in the training or validation series")
    info = {"steps_total": len(index), "nodes": len(graph.nodes), "links": len(data.links),
            "train": [str(index[train_lo]), str(index[train_hi - 1])],
            "val": [str(index[val_lo]), str(index[val_hi - 1])],
            "test": [str(index[test_lo]), str(index[test_hi - 1])],
            "load_seconds": round(time.perf_counter() - t0, 1)}
    print(f"{a.network} {a.minutes} min {a.form}: {series.shape}, train {info['train']}, val {info['val']}",
          flush=True)

    model_path = out / "model.pt"
    if a.split == "val":
        model = build_model(a.model, a.minutes, a)
        context = model.context_length
        info["train_windows"] = max(0, train_hi - train_lo - context - model.steps + 1)
        t1 = time.perf_counter()
        model.train(series[train_lo:train_hi], series[val_lo - context:val_hi], graph)
        info["train_seconds"] = round(time.perf_counter() - t1, 1)
        info["context"], info["horizon"] = model.context_length, model.steps
        for attribute in ("global_step", "stopped_by", "history", "train_seconds", "memory_backoffs",
                          "micro_batch_size", "eval_batch_size"):
            if hasattr(model, attribute):
                info["model_" + attribute] = getattr(model, attribute)
        if hasattr(model, "n_parameters"):
            info["parameters"] = model.n_parameters()
        if a.model in TRAINED:  # cloudpickle: GRU and GLSTaGAT build their modules from classes local to a function
            import cloudpickle
            torch.save(model, model_path, pickle_module=cloudpickle)
        first, last = val_lo, val_hi
    else:
        previous = json.loads((out / "result.json").read_text())
        if previous.get("status") != "ok":
            raise RuntimeError(f"the validation run in {out} did not finish (status {previous.get('status')})")
        if a.model in TRAINED:
            model = load_model(model_path, a.device)
        else:  # training-free models only need the graph (and Chronos its weights)
            model = build_model(a.model, a.minutes, a)
            model.train(series[train_lo:train_hi], series[val_lo - model.context_length:val_hi], graph)
        first, last = test_lo, test_hi

    starts = window_starts(first, last, model.context_length, model.steps, a.val_windows)
    per_window = model.context_length * series[0].size * 8
    batch = max(1, int(a.eval_memory_gb * 1e9 // per_window))
    info[a.split] = evaluate(model, series, starts, data, graph, routing, batch)
    test_starts = starts
    if a.split == "val" and a.then_test:
        test_starts = window_starts(test_lo, test_hi, model.context_length, model.steps, a.val_windows)
        info["test_scores"] = evaluate(model, series, test_starts, data, graph, routing, batch)
    if a.quantiles and (a.split == "test" or a.then_test):
        if not hasattr(model, "predict_quantiles"):
            raise ValueError(f"{a.model} has no quantile forecasts")
        levels = sorted(a.quantiles)

        def forecast(contexts):
            return {f"{level:g}": f for level, f in model.predict_quantiles(contexts, levels).items()}

        info["test_quantiles"] = evaluate_variants(forecast, model.context_length, model.steps, series, test_starts,
                                                   data, graph, routing, batch)
    if torch.cuda.is_available():
        info["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    return info


if __name__ == "__main__":
    sys.exit(main())
