"""
Abilene check: the study's implementations under the protocol of a paper that reports them on Abilene, next to the
published numbers. Abilene (ntf.data.abilene: 12 routers, 144 OD pairs, 48,096 five-minute steps) is the dataset of
all three papers, so this shows whether our models reach the published range before they are compared on SWITCH and
SURF, where no published numbers exist.

    python -m ntf.evaluation.literature --protocol gru                   # Cash & Wyglinski, Table I (GRU Local)
    python -m ntf.evaluation.literature --protocol glstagat              # Xing et al., Table I
    python -m ntf.evaluation.literature --protocol odformer --model odformer   # Huang et al., Table 1
    python -m ntf.evaluation.literature --protocol odformer --model mpgcn      # the same table's MPGCN row

Protocols, as far as the papers state them (chronological splits; scaling fit on the training part):
* gru: split 80 / 20, the last 10% of the training part for validation; 10 previous matrices in, the next one out;
  one GRU per OD pair (hidden 30, min-max scaling, Adam 1e-3, batch 32, at most 100 epochs, patience 5, min delta
  1e-5). RMSE and MAE on min-max-normalized values over the test part (the paper's table is "normalized average test
  error"; whether per pair or over all pairs is not stated, so both are reported).
* glstagat: split 70 / 10 / 20; 12 steps in; horizons 6 / 12 / 18 steps (30 / 60 / 90 minutes); MAE, RMSE in Mbit/s
  and SMAPE on each router's outgoing and incoming traffic (the model's own targets, d = 2).
* odformer: split 6 / 2 / 2; OD values clipped at their 98th percentile; 96 steps in (Table 1's input length for
  Abilene); horizons 192 / 288 / 384; Adam 1e-4, batch 16, at most 8 epochs. MSE and MAE are reported on the natural
  log of the values in the dataset's own unit (100 bytes per 5 minutes), our reading of the paper's log-scaled
  metrics, and in Gbit/s. The paper's descriptions of its two IP datasets are swapped (the one it calls GEANT has
  Abilene's 5-minute steps and 48,097 intervals), so both of its table blocks are kept for comparison.

Deviations, to keep the check to about an hour per model: GLSTaGAT and ODformer are trained once for the longest
horizon and scored on its first 6 / 12 / 18 (192 / 288) steps, where the papers train one model per horizon; MPGCN
is a one-step model rolled out, so its single training is exact. Test scores use up to --test-windows evenly spaced
windows. Each run trains until early stopping or --max-minutes.

Writes experiments/literature/<protocol>-<model>/result.json: status, protocol, our scores and the paper's numbers.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from ntf.evaluation.forecasting import ROOT, load_series, provenance, write_json

OUT = ROOT / "experiments" / "literature"
UNITS_PER_GBPS = 1 / (100 * 8 / 300 / 1e9)  # Abilene's realOD unit: 100 bytes per 5 minutes

PAPERS = {
    "gru": {"source": "Cash & Wyglinski, arXiv:2509.15072, Table I: Abilene, normalized average test error",
            "rows": {"GRU Local": {"rmse": 2.89e-3, "mae": 1.88e-3}, "GRU EM": {"rmse": 0.294, "mae": 0.249},
                     "Histogram clustering": {"rmse": 2.38e-2, "mae": 1.80e-2},
                     "Source clustering": {"rmse": 0.286, "mae": 0.242}}},
    "glstagat": {"source": "Xing et al., arXiv:2505.07034, Table I: Abilene, MAE / RMSE (Mbit/s) / SMAPE (%)",
                 "rows": {"GLSTaGAT": {"6": [5.2619, 6.2408, 30.9784], "12": [4.0905, 5.0390, 28.1796],
                                       "18": [4.1244, 4.9163, 28.6257]},
                          "TGCN": {"6": [4.4565, 4.6260, 32.0368], "12": [4.4804, 4.6907, 32.0911],
                                   "18": [5.4577, 5.8607, 33.9991]}}},
    "odformer": {"source": "Huang et al., arXiv:2208.08218, Table 1: MSE / MAE (values read from the HTML version; "
                           "its two IP dataset descriptions are swapped)",
                 "rows": {"ODformer, block 'Abilene' (input 96)": {"192": [0.936, 0.578], "288": [0.961, 0.583],
                                                                   "384": [0.997, 0.602]},
                          "MPGCN, block 'Abilene' (input 96)": {"192": [1.132, 0.631], "288": [1.168, 0.655],
                                                                "384": [1.230, 0.669]},
                          "ODformer, block 'GEANT' (input 48)": {"96": [1.623, 0.908], "192": [1.735, 0.937],
                                                                 "288": [1.843, 0.940]},
                          "MPGCN, block 'GEANT' (input 48)": {"96": [1.741, 0.933], "192": [2.088, 1.085],
                                                              "288": [2.365, 1.259]}}},
}
MODELS = {"gru": ("gru",), "glstagat": ("glstagat",), "odformer": ("odformer", "mpgcn")}


def split(n: int, protocol: str) -> dict[str, tuple[int, int]]:
    if protocol == "gru":
        test = int(0.8 * n)
        val = int(0.9 * test)
        return {"train": (0, val), "val": (val, test), "test": (test, n)}
    shares = {"glstagat": (0.7, 0.8), "odformer": (0.6, 0.8)}[protocol]
    a, b = int(shares[0] * n), int(shares[1] * n)
    return {"train": (0, a), "val": (a, b), "test": (b, n)}


def build(protocol: str, model: str, max_minutes: float, device: str | None, val_windows: int | None = None):
    options = dict(max_minutes=max_minutes, max_steps_per_epoch=None, device=device, seed=42)
    if val_windows:  # smoke tests only
        options["max_val_windows"] = val_windows
    if protocol == "gru":
        from ntf.model.rnn import RecurrentModel
        return RecurrentModel(10, 1, cell="gru", mode="local", **{"max_val_windows": 2048, **options})
    if protocol == "glstagat":
        from ntf.model.glstagat import GLSTaGATGravity
        return GLSTaGATGravity(12, 18, max_epochs=2000, **{"max_val_windows": 2048, **options})
    if model == "odformer":
        from ntf.model.odformer import ODformer
        return ODformer(96, 384, max_epochs=8, eval_batch_size=4, **{"max_val_windows": 256, **options})
    from ntf.model.mpgcn import MPGCNForecastingModel
    return MPGCNForecastingModel(96, 384, eval_batch_size=8, **{"max_val_windows": 256, **options})


def forecasts(model, series: np.ndarray, starts: np.ndarray, batch: int) -> np.ndarray:
    context = model.context_length
    out = [model.predict(np.stack([series[s - context:s] for s in starts[k:k + batch]]))
           for k in range(0, len(starts), batch)]
    return np.concatenate(out)  # (W, H, N, N)


def score(protocol: str, predicted: np.ndarray, actual: np.ndarray, train: np.ndarray) -> dict:
    """The paper's metrics on (W, H, N, N) forecasts and truths."""
    if protocol == "gru":
        low, high = train.min(axis=0), train.max(axis=0)
        span = np.where(high - low > 0, high - low, np.nan)
        per_pair = [(predicted - low) / span, (actual - low) / span]
        overall = [(v - train.min()) / (train.max() - train.min()) for v in (predicted, actual)]
        result = {}
        for name, (p, a) in (("per_pair", per_pair), ("over_all_pairs", overall)):
            e = (p - a)[np.isfinite(p - a)]
            result[name] = {"rmse": float(np.sqrt((e ** 2).mean())), "mae": float(np.abs(e).mean())}
        return result
    if protocol == "glstagat":
        def totals(v):  # (W, H, N, 2): outgoing, incoming, in Mbit/s
            return 1000 * np.stack([v.sum(axis=3), v.sum(axis=2)], axis=-1)
        p, a = totals(predicted), totals(actual)
        result = {}
        for steps in (6, 12, 18):
            for label, (ps, at) in (("mean_over_steps", (p[:, :steps], a[:, :steps])),
                                    ("at_step", (p[:, steps - 1], a[:, steps - 1]))):
                e = ps - at
                denominator = np.abs(ps) + np.abs(at)
                nz = denominator > 0
                result.setdefault(str(steps), {})[label] = {
                    "mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                    "smape": float(100 * (2 * np.abs(e[nz]) / denominator[nz]).mean())}
        return result
    result = {}
    for steps in (96, 192, 288, 384):
        ps, at = predicted[:, :steps], actual[:, :steps]
        log_e = np.log1p(np.clip(ps, 0, None) * UNITS_PER_GBPS) - np.log1p(at * UNITS_PER_GBPS)
        e = ps - at
        result[str(steps)] = {"mse_log": float((log_e ** 2).mean()), "mae_log": float(np.abs(log_e).mean()),
                              "mse_gbps": float((e ** 2).mean()), "mae_gbps": float(np.abs(e).mean())}
    return result


def run(a) -> dict:
    series, data, graph, _ = load_series("abilene", 5, "od")  # (T, 12, 12) Gbit/s
    parts = split(len(series), a.protocol)
    if a.protocol == "odformer":  # clip at the 98th percentile of each OD pair's training values
        series = np.minimum(series, np.percentile(series[slice(*parts["train"])], 98, axis=0))
    model = build(a.protocol, a.model, a.max_minutes, a.device, a.val_windows)
    context, horizon = model.context_length, model.steps
    (train_lo, train_hi), (val_lo, val_hi), (test_lo, test_hi) = parts["train"], parts["val"], parts["test"]
    started = time.perf_counter()
    model.train(series[train_lo:train_hi], series[val_lo - context:val_hi], graph)
    info = {"split_steps": {k: list(v) for k, v in parts.items()}, "context": context, "horizon": horizon,
            "train_seconds": round(time.perf_counter() - started, 1)}
    for attribute in ("global_step", "stopped_by", "history", "memory_backoffs", "micro_batch_size"):
        if hasattr(model, attribute):
            info["model_" + attribute] = getattr(model, attribute)
    starts = np.arange(max(test_lo, context), test_hi - horizon + 1)
    starts = starts[np.linspace(0, len(starts) - 1, min(a.test_windows, len(starts))).round().astype(int)]
    t1 = time.perf_counter()
    predicted = forecasts(model, series, starts, a.batch)
    actual = np.stack([series[s:s + horizon] for s in starts])
    info.update(test_windows=int(len(starts)), test_seconds=round(time.perf_counter() - t1, 1),
                scores=score(a.protocol, predicted, actual, series[train_lo:train_hi]))
    return info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", required=True, choices=list(PAPERS))
    p.add_argument("--model", default=None, help="for --protocol odformer: odformer or mpgcn")
    p.add_argument("--max-minutes", type=float, default=60.0, help="wall-clock training limit")
    p.add_argument("--test-windows", type=int, default=1024)
    p.add_argument("--batch", type=int, default=64, help="test windows per predict call")
    p.add_argument("--device", default=None)
    p.add_argument("--val-windows", type=int, default=None, help="smoke tests only: fewer validation windows")
    a = p.parse_args(argv)
    a.model = a.model or MODELS[a.protocol][0]
    if a.model not in MODELS[a.protocol]:
        p.error(f"--protocol {a.protocol} runs {MODELS[a.protocol]}")
    out = OUT / f"{a.protocol}-{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    record = {"protocol": a.protocol, "model": a.model, "options": vars(a), "status": "running",
              "paper": PAPERS[a.protocol], "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    try:
        record.update(provenance())
        write_json(out / "result.json", record)
        record.update(run(a))
        record["status"] = "ok"
    except Exception as error:
        import torch

        oom = isinstance(error, torch.cuda.OutOfMemoryError) or "out of memory" in str(error).lower()
        record.update(status="oom" if oom else "failed", error=f"{type(error).__name__}: {error}",
                      traceback=traceback.format_exc())
        print(record["traceback"], file=sys.stderr)
    record["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    write_json(out / "result.json", record)
    print(json.dumps({k: record.get(k) for k in ("status", "scores", "error")}, default=str))
    return 0 if record["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
