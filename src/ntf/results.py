"""
Every result of the project as tables in one markdown file, and the report's figure, from the saved results (no
training): the SWITCH link-sleep sweep (experiments/rl_runs/switch-sweep), the Hypnos evaluations
(experiments/rl_runs/hypnos), the forecasting study (experiments/forecast_runs) and the Abilene check against the
literature (experiments/literature), as ntf.jobs writes them or the results archive unpacks them (README). Numbers
only, no interpretation.

    python main.py results     # -> experiments/results/RESULTS.md and every figure of the report, each as .pdf
                               #    (for LaTeX) and .csv (every number plotted): fig_traffic (dataset),
                               #    forecast_decision (forecast error and Hypnos with forecasts), controllers (every
                               #    controller per delay setting), ppo (sleep vs. loss, stability) and appendix_*
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from ntf import jobs
from ntf.rl.forecasts import ORACLE, chronos_file

ROOT = jobs.ROOT
SWEEP = ROOT / jobs.RL_SWEEP
HYPNOS = ROOT / "experiments/rl_runs/hypnos"
FORECASTS = ROOT / "experiments/forecast_runs"
LITERATURE = ROOT / "experiments/literature"
OUT = ROOT / "experiments/results"
CONTROLLERS = {"all on": "on", "Hypnos": "hyp", "BC (Hypnos clone)": "bc", "PPO (best_model)": "ppo"}
METRICS = {"asleep_share": "asleep", "lost_pct": "lost", "reward": "rew", "switches": "sw", "flaps": "flaps",
           "woken": "woken", "steps_with_loss": "lossy", "max_util": "maxu"}
TEST = (18841, 21717)
INPUT_ORDER = ["none", "5min", "1h", "1d", "all", "all-q50", "oracle"]
SIZE_ORDER = ["64x64", "256x256", "512x512", "256x256x256"]
DELAY_ORDER = ["0/0", "0/5", "5/5", "0/10", "5/10", "5/15", "10/15", "10/60"]
FC_MODELS = {"persistence": "persistence", "seasonal_naive": "seasonal naive", "chronos": "Chronos-2", "ttm": "TTM-R2",
             "gru": "GRU", "glstagat": "GLSTaGAT", "mpgcn": "MPGCN", "odformer": "ODformer"}
FC_TRAINED = {"gru", "glstagat", "mpgcn", "odformer"}
FC_MIN_DELTA = 1e-5  # ntf.model.torch_model default: smaller improvements do not reset patience
FC_QUANTILES = ["0.5", "0.8", "0.9", "0.95"]


def load() -> pd.DataFrame:
    rows = []
    for code in jobs.rl_ids():
        path = SWEEP / Path(jobs.rl_job(code).out).name
        s = jobs.rl_settings(code)
        row = {k: s[k] for k in ("id", "variant", "scale", "sleep_min", "wake_min", "forecasts", "seed", "hidden")}
        row["size"] = s["size"]
        row["group"] = f"main-h{s['hidden']}" if s["size"] else s["variant"]
        row["hidden"] = s["hidden"] or "GATv2"
        row["delays"] = f"{s['sleep_min']}/{s['wake_min']}"
        row["dir"] = path.name
        if (path / "evaluations.npz").exists() and (path / "test.json").exists():
            v = np.load(path / "evaluations.npz")["results"][:, 0]
            row |= {"evals": len(v), "best_at": int(v.argmax()) + 1, "val_first": v[0], "val_best": v.max()}
        row["done"] = (path / "test.json").exists()
        if row["done"]:
            j = json.loads((path / "test.json").read_text())
            t = j["training"]
            row |= {"steps": t["timesteps"], "hours": t["seconds"] / 3600,
                    "stop": t["stopped_by"] or "1M steps"}
            for name, k in CONTROLLERS.items():
                for metric, short in METRICS.items():
                    if name in j["test"]:
                        value = j["test"][name][metric]
                        row[f"{k}_{short}"] = 100 * value if metric == "asleep_share" else value
        rows.append(row)
    return pd.DataFrame(rows)


def hypnos() -> pd.DataFrame:
    """Every Hypnos evaluation (ntf.evaluation.hypnos), one row per setting and controller."""
    h = pd.DataFrame([row for f in sorted(HYPNOS.glob("*.json")) for row in json.loads(f.read_text())])
    h["delays"] = h.sleep_min.astype(str) + "/" + h.wake_min.astype(str)
    h["asleep"] = 100 * h.asleep_share
    return h.drop_duplicates(["scale", "delays", "controller"])


def forecast_runs() -> pd.DataFrame:
    """
    One row per run of the forecasting study: its test.json, which holds every score (symmetric, asymmetric and, for
    Chronos-2, per quantile level), and result.json. The study's own runs were scored for the asymmetric and quantile
    scores in a second pass over the same test windows, saved as rescore.json (rescore.mismatch.json where that pass's
    WAPE was more than 0.05 from test.json's); those scores are taken from it where it exists.
    """
    rows = []
    for f in sorted(FORECASTS.glob("*/*/*/*/test.json")):
        net, minutes, form, model = f.parts[-5:-1]
        test = json.loads(f.read_text())
        rescored = [p for p in (f.with_name("rescore.json"), f.with_name("rescore.mismatch.json")) if p.exists()]
        r = json.loads(rescored[0].read_text()) if rescored else test
        t, test = r["test"], test["test"]
        row = {"network": net, "minutes": int(minutes.removesuffix("min")), "form": form, "model": model,
               "mismatch": bool(rescored) and rescored[0].name == "rescore.mismatch.json",
               "windows": test["windows"], "wape": test["wape"], "wape_t1": test["wape_first_step"],
               "od_wape": test.get("od_wape"), "rescore_wape": t["wape"], "under": t["under_wape"],
               "over": t["over_wape"], "under_share": t["under_share"], "wql_90": t["wql_90"], "wql_95": t["wql_95"]}
        result = f.parent / "result.json"
        if model in FC_TRAINED and result.exists():
            res = json.loads(result.read_text())
            history = res.get("model_history") or []
            best, kept = float("inf"), None
            for x in history:  # the state kept: the last epoch that beat the best by more than min_delta
                if x.get("val_loss") is not None and x["val_loss"] < best - FC_MIN_DELTA:
                    best, kept = x["val_loss"], x["epoch"]
            row |= {"stop": res.get("model_stopped_by"), "epochs": len(history), "kept": kept,
                    "train_min": (res.get("model_train_seconds") or 0) / 60, "steps": res.get("model_global_step")}
        for q, s in (r.get("quantiles") or {}).items():
            row |= {f"q{q} {k}": s[v] for k, v in (("WAPE", "wape"), ("under", "under_wape"), ("over", "over_wape"),
                                                   ("under share", "under_share"), ("wQL 0.9", "wql_90"),
                                                   ("wQL 0.95", "wql_95"))}
        rows.append(row)
    df = pd.DataFrame(rows)
    return df


def literature_runs() -> dict:
    """The Abilene checks (ntf.evaluation.literature): '<protocol>-<model>' -> result.json."""
    return {f.parent.name: json.loads(f.read_text()) for f in sorted(LITERATURE.glob("*/result.json"))}


def forecasting_sections() -> list[str]:
    """Sections 13 (forecasting study on SWITCH and SURF) and 14 (Abilene check), as markdown lines."""
    out = []
    add = out.append
    fc = forecast_runs()
    fc["name"] = fc.model.map(FC_MODELS) + np.where(fc.mismatch, " ¹", "")
    fc["rank"] = fc.model.map({m: i for i, m in enumerate(FC_MODELS)})
    fc["net_rank"] = (fc.network != "switch").astype(int)
    fc = fc.sort_values(["net_rank", "form", "minutes", "rank"])
    nets = [("switch", "SWITCH"), ("surf", "SURF")]

    def grid(x: pd.DataFrame, value: str, minutes=(5, 10, 60), suffix: str = "") -> pd.DataFrame:
        p = x.pivot_table(index="model", columns="minutes", values=value, aggfunc="first")
        p = p.reindex([m for m in FC_MODELS if m in p.index]).reindex(columns=list(minutes))
        p.index = pd.Index([FC_MODELS[m] for m in p.index], name="model")
        return p.rename(columns=lambda c: f"{c} min{suffix}")

    add("## 13. Forecasting models (SWITCH, SURF)\n")
    add("Runs of the forecasting study. Symmetric scores: each run's `test.json`. Under / over and quantile scores: the "
        "same test windows, scored in a second pass (`rescore.json` where present).\n")
    add("- Splits (fixed dates): SWITCH train up to 29 Jan 2024, validation 29 Jan – 4 Feb, test from 4 Mar; SURF "
        "train up to 8 Apr 2024, validation 8 Apr, test from 9 Apr. Scaling statistics are fit on the training split.")
    add("- Granularity 5, 10 or 60 minutes; horizon one hour (12 / 6 / 1 steps).")
    add("- Form: `link` forecasts the link-load matrix; `od` forecasts the OD matrix and maps it onto the links with the "
        "all-on routing matrix. Both are scored on the measured link loads; `od` runs also on the OD cells.")
    add("- Inputs: GRU 10, GLSTaGAT 12, MPGCN 7, ODformer 96 steps (each paper's input length); persistence, seasonal "
        "naive (the same time one day earlier), Chronos-2 (`amazon/chronos-2`, zero-shot, median) and TTM-R2 "
        "(`ibm-granite/granite-timeseries-ttm-r2`, head fine-tuned on 10% of the training windows, backbone frozen) "
        "one day: 288 / 144 / 24 steps (TTM-R2 at least 52).")
    add("- Trained models (GRU, GLSTaGAT, MPGCN, ODformer): each paper's batch size and epoch limit, early stopping on "
        "the validation MAE in Gbit/s, and a wall-clock limit (`jobs.CAP_MINUTES`, halved on SURF): GRU 150 / 90 / 45, "
        "MPGCN 150 / 100 / 50, GLSTaGAT 90 / 60 / 30, ODformer 300 / 240 / 150 minutes at 5 / 10 / 60-minute steps.")
    add("- Not run: GLSTaGAT on link matrices (it forecasts OD matrices), ODformer on SURF.")
    per_count = "; ".join(f"{w}: " + ", ".join(f"{n.upper()} {m} min `{fm}`" for n, m, fm in
                                               sorted(set(zip(g.network, g.minutes, g.form)), key=lambda c: (c[0] != "switch", c[1], c[2])))
                          for w, g in fc.groupby("windows"))
    add(f"- Scores over test windows evenly spaced in the test split ({per_count}). WAPE = 100 × "
        "Σ|forecast − actual| / Σ|actual| over windows, horizon steps and links (or OD cells); first step: the same "
        "over the first horizon step only. Under = 100 × Σ max(actual − forecast, 0) / Σ|actual|, over = 100 × "
        "Σ max(forecast − actual, 0) / Σ|actual| (under + over = WAPE). Under share: % of points forecast below the "
        "actual value. wQL q = 200 × Σ (q × shortfall + (1 − q) × excess) / Σ|actual| (= WAPE at q = 0.5).")
    if fc.mismatch.any():
        m = fc[fc.mismatch].iloc[0]
        add(f"- ¹ {FC_MODELS[m.model]}, {m.network.upper()} {m.minutes} min {m.form}: the rescore's WAPE "
            f"({m.rescore_wape:.2f}) differs from `test.json`'s ({m.wape:.2f}) by more than the rescore's 0.05 "
            "tolerance (`rescore.mismatch.json`); its under / over / quantile scores are from that second pass.")
    add("")

    add("### 13.1 WAPE on link loads (%)\n")
    for net, label in nets:
        for form in ("link", "od"):
            x = fc[(fc.network == net) & (fc.form == form)]
            if x.empty:
                continue
            add(f"{label}, `{form}`:\n")
            t = pd.concat([grid(x, "wape"), grid(x, "wape_t1", (5, 10), ", first step")], axis=1)
            add(table(t))
            add("")

    add("### 13.2 WAPE on OD cells (%), `od` runs\n")
    for net, label in nets:
        x = fc[(fc.network == net) & (fc.form == "od")]
        if not x.empty:
            add(f"{label}:\n")
            add(table(grid(x, "od_wape")))
            add("")

    add("### 13.3 Under- and over-forecasts on link loads (%)\n")
    add("Chronos-2 q0.9: the same Chronos-2 run scored at its 0.9 quantile forecast (section 13.5); the other rows "
        "are point forecasts (Chronos-2: its median).\n")
    cols = ["minutes", "name", "wape", "under", "over", "under_share", "wql_90", "wql_95"]
    for net, label in nets:
        for form in ("link", "od"):
            x = fc[(fc.network == net) & (fc.form == form)]
            if x.empty:
                continue
            c = x[x.model == "chronos"]
            q9 = c.assign(name="Chronos-2 q0.9", rank=c["rank"] + 0.5,  # right after the median row
                          **{col: c[f"q0.9 {k}"] for col, k in
                             (("wape", "WAPE"), ("under", "under"), ("over", "over"), ("under_share", "under share"),
                              ("wql_90", "wQL 0.9"), ("wql_95", "wQL 0.95"))})
            t = pd.concat([x, q9]).sort_values(["minutes", "rank"])[cols].rename(
                columns={"name": "model", "wape": "WAPE", "under_share": "under share", "wql_90": "wQL 0.9",
                         "wql_95": "wQL 0.95"})
            add(f"{label}, `{form}`:\n")
            add(table(t, {"minutes": ".0f"}, index=False))
            add("")

    add("### 13.4 Trained models: how training ended\n")
    add("Epoch kept: the last epoch that improved the best validation loss by more than 1e-5 (the state tested). "
        "Stop: patience (early stopping), max_minutes (wall-clock limit), max_epochs (the paper's epoch limit). "
        "ODformer's epochs are rounds of 50 optimizer steps.\n")
    t = fc[fc.model.isin(FC_TRAINED)].sort_values(["rank", "net_rank", "form", "minutes"]).copy()
    t["network"] = t.network.str.upper()
    t = t[["name", "network", "form", "minutes", "stop", "epochs", "kept", "steps", "train_min"]].rename(
        columns={"name": "model", "kept": "epoch kept", "steps": "optimizer steps", "train_min": "training min"})
    add(table(t, {"minutes": ".0f", "epochs": ".0f", "epoch kept": ".0f", "optimizer steps": ",.0f",
                  "training min": ".1f"}, index=False))
    add("")

    add("### 13.5 Chronos-2 quantiles on link loads (%)\n")
    add("One Chronos-2 pass per run, scored at its 0.5 / 0.8 / 0.9 / 0.95 quantile forecasts (0.5 = the tables "
        "above).\n")
    rows = []
    for _, r in fc[fc.model == "chronos"].iterrows():
        for q in FC_QUANTILES:
            if f"q{q} WAPE" in r and pd.notna(r[f"q{q} WAPE"]):
                rows.append({"network": r.network.upper(), "form": r.form, "minutes": r.minutes, "quantile": q,
                             "WAPE": r[f"q{q} WAPE"], "under": r[f"q{q} under"], "over": r[f"q{q} over"],
                             "wQL 0.9": r[f"q{q} wQL 0.9"]})
    add(table(pd.DataFrame(rows), {"minutes": ".0f"}, index=False))
    add("")

    lit = literature_runs()
    add("## 14. Abilene check against published numbers\n")
    add("Our implementations under the protocol of a paper that reports them on Abilene (12 routers, 144 OD pairs, "
        "48,096 five-minute steps), next to that paper's table.\n")
    rows = []
    for name, r in lit.items():
        s = r["split_steps"]
        rows.append({"protocol": r["protocol"], "model": r["model"], "train": f"{s['train'][0]}–{s['train'][1]}",
                     "validation": f"{s['val'][0]}–{s['val'][1]}", "test": f"{s['test'][0]}–{s['test'][1]}",
                     "input": r["context"], "horizon": r["horizon"], "stop": r.get("model_stopped_by"),
                     "training min": r["train_seconds"] / 60, "test windows": r["test_windows"]})
    add(table(pd.DataFrame(rows), {"training min": ".0f"}, index=False))
    add("")

    r = lit.get("gru-gru")
    if r:
        add("### 14.1 GRU (Cash & Wyglinski, arXiv:2509.15072, Table I)\n")
        add("Split 80 / 20, the last 10% of the training part for validation; 10 matrices in, the next one out; one "
            "GRU per OD pair (hidden 30, min-max scaling, Adam 1e-3, batch 32, at most 100 epochs, patience 5). "
            "RMSE and MAE on min-max-normalised values over the test part; the paper's \"normalized average test "
            "error\" does not say whether per pair or over all pairs, so both are given.\n")
        t = [{"row": "ours, GRU Local, per pair", **r["scores"]["per_pair"]},
             {"row": "ours, GRU Local, over all pairs", **r["scores"]["over_all_pairs"]}]
        t += [{"row": f"paper, {k}", **v} for k, v in r["paper"]["rows"].items()]
        add(table(pd.DataFrame(t)[["row", "rmse", "mae"]].rename(columns={"rmse": "RMSE", "mae": "MAE"}),
                  {"RMSE": ".3g", "MAE": ".3g"}, index=False))
        add("")

    r = lit.get("glstagat-glstagat")
    if r:
        add("### 14.2 GLSTaGAT (Xing et al., arXiv:2505.07034, Table I)\n")
        add("Split 70 / 10 / 20; 12 steps in; MAE and RMSE in Mbit/s and SMAPE in % on each router's outgoing and "
            "incoming traffic. Trained once for 18 steps and scored on the first 6 / 12 / 18 (the paper trains one "
            "model per horizon). Ours: mean over steps 1 … h, and at step h. Cells: MAE / RMSE / SMAPE.\n")
        fmt3 = lambda v: " / ".join(f"{x:.2f}" for x in v)
        t = []
        for h, s in r["scores"].items():
            row = {"horizon (steps)": h,
                   "ours, mean over steps": fmt3([s["mean_over_steps"][k] for k in ("mae", "rmse", "smape")]),
                   "ours, at step h": fmt3([s["at_step"][k] for k in ("mae", "rmse", "smape")])}
            row |= {f"paper, {k}": fmt3(v[h]) if h in v else "–" for k, v in r["paper"]["rows"].items()}
            t.append(row)
        add(table(pd.DataFrame(t), index=False))
        add("")

    runs = {k: lit[k] for k in ("odformer-odformer", "odformer-mpgcn") if k in lit}
    if runs:
        add("### 14.3 ODformer and MPGCN (Huang et al., arXiv:2208.08218, Table 1)\n")
        add("Split 6 / 2 / 2; OD values clipped at their 98th percentile; 96 steps in; Adam 1e-4, batch 16, at most 8 "
            "epochs. Trained once for 384 steps and scored on the first 96 / 192 / 288 / 384. MSE and MAE on the "
            "natural log of the values in the dataset's unit (100 bytes per 5 minutes), and in Gbit/s. The paper's two "
            "IP-dataset blocks are both given ('Abilene', input 96; 'GEANT', input 48): its descriptions of the two "
            "datasets are swapped. Cells: MSE / MAE.\n")
        paper = next(iter(runs.values()))["paper"]["rows"]
        horizons = sorted({int(h) for r in runs.values() for h in r["scores"]} |
                          {int(h) for v in paper.values() for h in v})
        fmt2 = lambda a, b: f"{a:.3f} / {b:.3f}"
        t = []
        for h in map(str, horizons):
            row = {"horizon (steps)": h}
            for k, r in runs.items():
                s = r["scores"].get(h)
                row[f"ours, {FC_MODELS[r['model']]} (log)"] = fmt2(s["mse_log"], s["mae_log"]) if s else "–"
            row |= {f"paper, {k}": fmt2(*v[h]) if h in v else "–" for k, v in paper.items()}
            t.append(row)
        add(table(pd.DataFrame(t), index=False))
        add("")
        t = []
        for h in map(str, horizons):
            row = {"horizon (steps)": h}
            for k, r in runs.items():
                s = r["scores"].get(h)
                row[f"ours, {FC_MODELS[r['model']]}: MSE (Gbit/s)²"] = s["mse_gbps"] if s else None
                row[f"ours, {FC_MODELS[r['model']]}: MAE (Gbit/s)"] = s["mae_gbps"] if s else None
            t.append(row)
        add("Ours in Gbit/s:\n")
        add(table(pd.DataFrame(t), {c: ".2e" for c in t[0] if c != "horizon (steps)"}, index=False))
        add("")
    return out


def table(df: pd.DataFrame, fmt: dict | None = None, index: bool = True) -> str:
    """Markdown table; floats with 2 decimals unless fmt names another format for the column."""
    fmt = fmt or {}
    if index:
        df = df.reset_index()
    if "delays" in df.columns:  # in DELAY_ORDER, the rest of the row order kept
        df = df.iloc[sorted(range(len(df)), key=lambda i: DELAY_ORDER.index(str(df["delays"].iloc[i])))]
    cols = [str(c) if not isinstance(c, tuple) else " ".join(map(str, c)) for c in df.columns]

    def cell(c, v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "–"
        if c == "scale":
            return f"×{v:g}"
        if c in fmt:
            return format(v, fmt[c])
        if isinstance(v, (float, np.floating)):
            return f"{v:.2f}"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(cell(c, v) for c, v in zip(cols, r.values)) + " |")
    return "\n".join(lines)


def order(df: pd.DataFrame, level: str, values: list) -> pd.DataFrame:
    return df.reindex([v for v in values if v in df.columns], axis=1) if level == "columns" else df


def pval(x: pd.Series) -> float:
    x = x.dropna()
    return wilcoxon(x).pvalue if len(x) >= 6 and (x != 0).any() else np.nan


def paired(df: pd.DataFrame, against: str, keys: list, by: str, groups: list) -> pd.DataFrame:
    """Differences of PPO test metrics between each value of `by` and `against`, matched on `keys`."""
    if df.empty:
        return pd.DataFrame()
    w = df.pivot_table(index=keys, columns=by, values=["ppo_rew", "ppo_lost", "ppo_asleep"])
    rows = []
    for g in groups:
        if g == against or g not in w["ppo_rew"].columns:
            continue
        r = (w["ppo_rew"][g] - w["ppo_rew"][against]).dropna()
        if r.empty:
            continue
        lost = (w["ppo_lost"][g] - w["ppo_lost"][against]).dropna()
        asleep = (w["ppo_asleep"][g] - w["ppo_asleep"][against]).dropna()
        p = pval(r)
        rows.append({by: g, "pairs": len(r), "higher reward": int((r > 0).sum()), "median Δ reward": r.median(),
                     "mean Δ reward": r.mean(), "median Δ lost %": lost.median(),
                     "median Δ asleep %": asleep.median(),
                     "p (Wilcoxon)": "–" if np.isnan(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"})
    return pd.DataFrame(rows)


def report() -> None:
    """RESULTS.md: every table."""
    d = load()
    f = d[d.done].copy()
    main_ = f[f.group == "main"]
    h = hypnos()
    out = []
    add = out.append
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    add("# SWITCH sleep-controller and forecasting results\n")
    add(f"Generated {stamp}.\n")

    add("## 1. Status\n")
    st = d.groupby("group").agg(jobs=("id", "size"), finished=("done", "sum"))
    st["not finished"] = st.jobs - st.finished
    add(table(st.astype(int)))
    add(f"\nFinished: {int(d.done.sum())} of {len(d)}.\n")
    missing = d[~d.done]
    if len(missing):
        add("Not finished (job ids):\n")
        for g, x in missing.groupby("group"):
            add(f"- {g}: " + ", ".join(map(str, x.id)))
        add("")

    add("## 2. Setup\n")
    add("- Network: SWITCH, 238 cables (230 can sleep). Split: train [10777, 16825), validation [16825, 18841), "
        f"test [{TEST[0]}, {TEST[1]}) in 5-minute steps (train 5–25 Feb 2024, validation 26 Feb – 3 Mar, test 4–13 "
        "Mar); 2875 test steps.")
    add("- Demand scale: every OD demand multiplied by ×1, ×1.5, ×2, ×3 or ×4 (forecast inputs scaled alike).")
    add("- Delays (sleep / wake, minutes): 0/0, 10/15, 10/60; 0/5, 0/10, 5/5, 5/10 and 5/15 in the short-delay runs (64×64 and "
        "256×256 with `none`, `all`, `oracle`).")
    add("- Controllers on the test period: all on; Hypnos; BC clone (Hypnos cloned by behaviour cloning + 1 DAgger "
        "round, same policy network as PPO); PPO (initialised from the clone except `scratch`; the checkpoint with "
        "the best validation reward is tested).")
    add("- PPO: SB3, 4 environments × 2048 steps per update, at most 1,000,000 steps, validation every 20,000 steps "
        "on the whole validation period, early stopping after 11 validations in a row without a new best, counted "
        "from the 11th validation; time limit 14 h of PPO (pyg: 20 h). MLP policy 64×64 (SB3 default) unless "
        "stated; pyg: PyTorch Geometric GATv2 policy.")
    add("- Asleep %: mean share of cables asleep over the test steps (a cable counts as asleep when it carries no "
        "traffic). Lost %: 100 × demand lost / demand over the test period. Switches: cable state changes over the "
        "test period. Flaps: switches within 12 steps of the cable's previous switch.")
    add("- Forecast inputs (Chronos-2, q0.9 unless stated): 5min = next 3 steps; 1h = mean of the clock hour of the "
        "next step; 1d = mean of the local day of the next step; all = the three together; all-q50 = all at q0.5; "
        "oracle = all three computed from the actual loads.")
    add("- Tables give medians over runs (seeds) unless stated; n = number of runs. Paired comparisons match runs "
        "on delays, scale and seed (and forecast input for MLP sizes); Δ = first minus second; p = two-sided "
        "Wilcoxon signed-rank test (scipy, zero differences dropped), given when there are at least 6 pairs.\n")

    add("## 3. Training length\n")
    add("Finished runs. Stop: patience (early stopping), time (14 h limit), 1M steps (step budget reached). "
        "Best at: validation number of the tested checkpoint (1 = first).\n")
    tl = f.groupby("group").agg(runs=("id", "size"), patience=("stop", lambda s: (s == "patience").sum()),
                                time=("stop", lambda s: (s == "time").sum()),
                                full=("stop", lambda s: (s == "1M steps").sum()),
                                steps=("steps", "median"), hours=("hours", "median"), validations=("evals", "median"),
                                best_at=("best_at", "median"))
    add(table(tl.rename(columns={"full": "1M steps", "best_at": "best at"}),
              {"runs": "d", "patience": "d", "time": "d", "1M steps": "d", "steps": ",.0f", "validations": ".0f",
               "best at": ".0f", "hours": ".1f"}))
    add("")

    add("## 4. Hypnos evaluations (laptop)\n")
    add("Same environment, reward settings (λ = 1000, flap = 12) and test period, one run each. Hypnos decides at "
        "step t from the loads of step t. `Hypnos, perfect next step`: from the actual loads of step t+1. `Hypnos, "
        "perfect lookahead`: per link the maximum actual load over t+1 … t+1+wake steps (0/5, 5/5: t+2; 0/10, 5/10: t+3; "
        "5/15, 10/15: t+4; 10/60: t+13); not run without delays. `Hypnos, <source> forecasts`: per link the maximum over the "
        "forecast rows t+1 (0/0), t+1 … t+2 (0/5, 5/5), t+1 … t+3 (0/10, 5/10, 5/15, 10/15) or t+1 … t+3 and the hourly row (10/60), "
        "from the Chronos q0.9 or q0.5 file or the oracle file (section 12).\n")
    hv = h.copy()
    cols = ["delays", "scale", "controller", "asleep", "lost_pct", "reward", "switches", "flaps", "steps_with_loss",
            "max_util"]
    hv = hv.assign(delays=pd.Categorical(hv.delays, DELAY_ORDER)).sort_values(["delays", "scale", "controller"])
    add(table(hv[cols].rename(columns={"asleep": "asleep %", "lost_pct": "lost %", "steps_with_loss": "steps with loss",
                                       "max_util": "max util"}),
              {"switches": "d", "flaps": "d", "steps with loss": "d"}, index=False))
    add("")

    add("## 5. Main grid, 64×64: Hypnos, clone and PPO\n")
    add("All `main` runs with the 64×64 MLP, every forecast input pooled (Hypnos does not use the inputs; the clone "
        "and PPO do).\n")
    g = main_.groupby(["delays", "scale"])
    t5 = g.agg(n=("id", "size"), **{f"{c} {m}": (f"{k}_{m2}", "median") for c, k in
                                    (("Hypnos", "hyp"), ("clone", "bc"), ("PPO", "ppo"))
                                    for m, m2 in (("asleep %", "asleep"), ("lost %", "lost"), ("reward", "rew"))})
    add(table(t5, {"n": "d"}))
    add("\nSwitches and flaps over the test period (medians):\n")
    t5b = g.agg(**{f"{c} {m}": (f"{k}_{m2}", "median") for c, k in (("Hypnos", "hyp"), ("clone", "bc"), ("PPO", "ppo"))
                   for m, m2 in (("switches", "sw"), ("flaps", "flaps"))})
    add(table(t5b, {c: ".0f" for c in t5b.columns}))
    dr = main_.ppo_rew - main_.bc_rew
    add(f"\nCounts over the {len(main_)} runs: PPO reward > clone reward in {(dr > 0).sum()}; PPO reward > Hypnos "
        f"reward in {(main_.ppo_rew > main_.hyp_rew).sum()}; PPO lost % < Hypnos lost % in "
        f"{(main_.ppo_lost < main_.hyp_lost).sum()}; PPO asleep % < Hypnos asleep % in "
        f"{(main_.ppo_asleep < main_.hyp_asleep).sum()}.\n")
    add("PPO reward − clone reward, per delay setting:\n")
    q = main_.assign(d=dr).groupby("delays").d.describe()
    add(table(q.rename(columns={"count": "n"}), {"n": ".0f"}))
    add("")

    add("## 6. Forecast inputs, 64×64\n")
    for metric, name in (("ppo_rew", "PPO test reward"), ("ppo_lost", "PPO lost %"), ("ppo_asleep", "PPO asleep %")):
        add(f"{name}, median over seeds:\n")
        p = main_.pivot_table(index=["delays", "scale"], columns="forecasts", values=metric, aggfunc="median")
        add(table(order(p, "columns", INPUT_ORDER)))
        add("")
    add("Runs per cell:\n")
    n6 = main_.pivot_table(index=["delays", "scale"], columns="forecasts", values="id", aggfunc="size")
    add(table(order(n6, "columns", INPUT_ORDER).fillna(0).astype(int)))
    add("")
    add("Paired with `none` (Δ = input − none):\n")
    for dl in DELAY_ORDER:
        x = paired(main_[main_.delays == dl], "none", ["scale", "seed"], "forecasts", INPUT_ORDER)
        if x.empty:
            continue
        add(f"Delays {dl}:\n")
        add(table(x, {"pairs": "d", "higher reward": "d", "median Δ lost %": ".3f"},
                  index=False))
        add("")

    add("## 7. MLP size\n")
    add("`main` runs with hidden layers other than 64×64: 10/15 delays with `none` and `all` for every size; "
        "256×256 also 10/15 `oracle` and 0/5, 5/5, 0/10, 5/10, 5/15 and 10/60 with `none`, `all`, `oracle`.\n")
    mlp = f[(f.variant == "main")]
    add("Paired with 64×64 (same delays, scale, forecast input, seed; Δ = size − 64×64):\n")
    add(table(paired(mlp, "64x64", ["delays", "scale", "forecasts", "seed"], "hidden", SIZE_ORDER),
              {"pairs": "d", "higher reward": "d", "median Δ lost %": ".3f"}, index=False))
    add("\nMedians over seeds, every delays / forecast cell with size-study runs:\n")
    cells = mlp[mlp["size"] > 0][["delays", "forecasts"]].drop_duplicates()
    sub = mlp.merge(cells, on=["delays", "forecasts"])
    for metric, name in (("ppo_rew", "reward"), ("ppo_lost", "lost %"), ("ppo_asleep", "asleep %")):
        p = sub.pivot_table(index=["delays", "forecasts", "scale"], columns="hidden", values=metric, aggfunc="median")
        add(f"PPO {name}:\n")
        add(table(order(p, "columns", SIZE_ORDER)))
        add("")
    n = sub.pivot_table(index=["delays", "forecasts", "scale"], columns="hidden", values="id", aggfunc="size")
    add("Runs per cell:\n")
    add(table(order(n, "columns", SIZE_ORDER).fillna(0).astype(int)))
    add("\nTraining length by size (finished runs in the cells above):\n")
    tl = sub.groupby("hidden").agg(runs=("id", "size"), patience=("stop", lambda s: (s == "patience").sum()),
                                   time=("stop", lambda s: (s == "time").sum()),
                                   full=("stop", lambda s: (s == "1M steps").sum()), steps=("steps", "median"),
                                   hours=("hours", "median")).reindex(SIZE_ORDER)
    add(table(tl.rename(columns={"full": "1M steps"}), {"runs": "d", "patience": "d", "time": "d", "1M steps": "d",
                                                         "steps": ",.0f", "hours": ".1f"}))
    add("\n256×256, forecast inputs paired with `none` (Δ = input − none):\n")
    h256 = f[f.group == "main-h256x256"]
    for dl in DELAY_ORDER:
        x = paired(h256[h256.delays == dl], "none", ["scale", "seed"], "forecasts", INPUT_ORDER)
        if x.empty:
            continue
        add(f"Delays {dl}:\n")
        add(table(x, {"pairs": "d", "higher reward": "d", "median Δ lost %": ".3f"}, index=False))
        add("")

    add("## 8. Controllers side by side\n")
    add("Test metrics per delays and scale. Hypnos columns: section 4 (perfect lookahead not run without delays). "
        "Clone: section 5 (64×64, all inputs pooled). PPO columns: median over seeds of `main` runs with the given "
        "MLP and forecast input (256×256 runs per cell: section 7).\n")
    names = {"Hypnos": "Hypnos", "Hypnos, Chronos q0.9 forecasts": "Hypnos + Chronos q0.9",
             "Hypnos, perfect lookahead": "Hypnos + perfect lookahead"}
    for metric, hmetric, name in (("rew", "reward", "Reward"), ("lost", "lost_pct", "Lost %"),
                                  ("asleep", "asleep", "Asleep %")):
        H = h[h.controller.isin(names)].pivot_table(index=["delays", "scale"], columns="controller",
                                                    values=hmetric).rename(columns=names)[list(names.values())]
        B = main_.groupby(["delays", "scale"])[f"bc_{metric}"].median().rename("clone 64×64")
        cols = [H, B]
        for hid, label in (("64x64", "PPO 64×64"), ("256x256", "PPO 256×256")):
            x = mlp[(mlp.hidden == hid) & mlp.forecasts.isin(["none", "all", "oracle"])]
            p = x.pivot_table(index=["delays", "scale"], columns="forecasts", values=f"ppo_{metric}",
                              aggfunc="median")
            p = order(p, "columns", ["none", "all", "oracle"])
            cols.append(p.rename(columns=lambda c: f"{label} {c}"))
        t = pd.concat(cols, axis=1)
        t = t.reindex(sorted(t.index, key=lambda i: (DELAY_ORDER.index(i[0]), i[1])))
        add(f"{name}:\n")
        add(table(t))
        add("")

    add("## 9. Reference point: loss weight, flap penalty, forecast quantile, GNN\n")
    add("10/15 delays, ×2 and ×3, 3 seeds. `main all` / `main all-q50`: 64×64 MLP with all forecasts at q0.9 / q0.5; "
        "`lam*` and `flap0`: as `main all` with λ or flap changed; `pyg`: GATv2 policy with `none` or `all`. "
        "Reward uses each run's own λ and flap.\n")
    ref = f[(f.delays == "10/15") & f.scale.isin([2, 3]) &
            (((f.group == "main") & f.forecasts.isin(["all", "all-q50"])) |
             f.group.isin(["lam100", "lam10000", "lam100000", "flap0", "pyg"]))]
    t9 = ref.groupby(["group", "forecasts", "scale"]).agg(
        n=("id", "size"), **{"PPO asleep %": ("ppo_asleep", "median"), "PPO lost %": ("ppo_lost", "median"),
                             "PPO reward": ("ppo_rew", "median"), "PPO switches": ("ppo_sw", "median"),
                             "clone asleep %": ("bc_asleep", "median"), "clone lost %": ("bc_lost", "median"),
                             "clone reward": ("bc_rew", "median"), "steps": ("steps", "median")})
    add(table(t9, {"n": "d", "PPO switches": ".0f", "steps": ",.0f"}))
    add("")

    add("## 10. No cloning (`scratch`)\n")
    add("PPO from a random initialisation, 64×64, no forecasts, every delay and scale, 3 seeds. Compared with the "
        "`main` runs without forecasts of the same cells (medians over seeds).\n")
    sc = f[f.group == "scratch"]
    mn = main_[main_.forecasts == "none"]
    a = sc.groupby(["delays", "scale"]).agg(n=("id", "size"), steps=("steps", "median"),
                                            **{"asleep %": ("ppo_asleep", "median"), "lost %": ("ppo_lost", "median"),
                                               "reward": ("ppo_rew", "median"), "switches": ("ppo_sw", "median")})
    b = mn.groupby(["delays", "scale"]).agg(**{"main steps": ("steps", "median"),
                                               "main asleep %": ("ppo_asleep", "median"),
                                               "main lost %": ("ppo_lost", "median"),
                                               "main reward": ("ppo_rew", "median")})
    add(table(a.join(b), {"n": "d", "steps": ",.0f", "main steps": ",.0f", "switches": ".0f"}))
    add("")

    add("## 11. GNN policy (`pyg`), finished runs\n")
    pg = f[f.group == "pyg"][["id", "scale", "delays", "forecasts", "seed", "steps", "stop", "ppo_asleep", "ppo_lost",
                              "ppo_rew", "bc_asleep", "bc_lost", "bc_rew"]]
    add(table(pg.rename(columns={"ppo_asleep": "PPO asleep %", "ppo_lost": "PPO lost %", "ppo_rew": "PPO reward",
                                 "bc_asleep": "clone asleep %", "bc_lost": "clone lost %", "bc_rew": "clone reward"}),
              {"id": "d", "seed": "d", "steps": ",.0f"}, index=False))
    add("")

    add("## 12. Forecast inputs against the actual loads (test period)\n")
    add(f"Steps [{TEST[0]}, {TEST[1]}), all 476 directed links, Gbit/s at scale ×1. WAPE = Σ|forecast − actual| / "
        "Σ actual; under = Σ max(actual − forecast, 0) / Σ actual; over = Σ max(forecast − actual, 0) / Σ actual "
        "(in %). Actual = the oracle file (same layout).\n")
    oracle = np.load(ORACLE, mmap_mode="r")[TEST[0]:TEST[1]].astype(np.float64)
    rows = []
    labels = ["5 min, t+1", "5 min, t+2", "5 min, t+3", "1 h", "1 d"]
    for name in ("all", "all-q50"):
        level = 0.9 if name == "all" else 0.5
        fc = np.concatenate([np.load(chronos_file(r, level), mmap_mode="r")[TEST[0]:TEST[1]]
                             for r in ("5min", "1h", "1d")], axis=1).astype(np.float64)
        for r, label in enumerate(labels):
            o, p = oracle[:, r], fc[:, r]
            s = o.sum()
            rows.append({"file": "q0.9" if name == "all" else "q0.5", "row": label,
                         "WAPE %": 100 * np.abs(p - o).sum() / s, "under %": 100 * np.clip(o - p, 0, None).sum() / s,
                         "over %": 100 * np.clip(p - o, 0, None).sum() / s})
    add(table(pd.DataFrame(rows), index=False))
    add("")

    for line in forecasting_sections():
        add(line)

    add("## Appendix: every finished run\n")
    add("Val first / best: validation reward (sum over the validation period) at the first validation and at the "
        "best. Hyp / clone / PPO: test metrics.\n")
    cols = {"id": "id", "group": "group", "scale": "scale", "delays": "delays", "forecasts": "forecasts",
            "seed": "seed", "steps": "steps", "stop": "stop", "hours": "hours", "evals": "vals", "best_at": "best at",
            "val_first": "val first", "val_best": "val best", "hyp_asleep": "Hyp asleep", "hyp_lost": "Hyp lost",
            "hyp_rew": "Hyp reward", "bc_asleep": "clone asleep", "bc_lost": "clone lost", "bc_rew": "clone reward",
            "ppo_asleep": "PPO asleep", "ppo_lost": "PPO lost", "ppo_rew": "PPO reward"}
    add(table(f.sort_values("id")[list(cols)].rename(columns=cols),
              {"id": "d", "seed": "d", "steps": ",.0f", "hours": ".1f", "vals": ".0f", "best at": ".0f",
               "val first": ",.0f", "val best": ",.0f"}, index=False))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "RESULTS.md").write_text("\n".join(out) + "\n")
    print(f"{int(d.done.sum())}/{len(d)} finished -> {(OUT / 'RESULTS.md').relative_to(ROOT)}")



# ----------------------------------------------------------------------------------------------- figure style

# The look of every report figure (main text and appendix): STIX serif at 6.5 pt (titles 7 pt), the plotted quantity
# in grey above the axes instead of a rotated y label, a hairline grid, and one colour per controller or forecast
# input, the same in every figure (Hypnos alone grey, Chronos q0.9 blue, Chronos q0.5 ochre, perfect forecasts
# lavender, PPO teal). The five colours were checked together with the dataviz palette validator: distinct for
# red-green and blue-yellow colour weakness, >= 3:1 contrast on white; markers and dashes separate them as well.
INK, AXIS, HAIR = "#191919", "#7a7a7a", "#cccccc"
C_HYPNOS, C_Q90, C_Q50, C_ORACLE, C_PPO = "#4d4d4d", "#2c6fb0", "#c27a26", "#9d82c9", "#2a9d7f"
C_TRAFFIC, C_LABEL = "#1f3b57", "#444444"  # the one series of the traffic figure; in-plot labels
BANDS = {"break": "#e8e8e8", "exams": "#f6e3c8", "lectures": "#d9e6f2"}  # pale calendar phases
COLUMN, WIDE = 3.5, 7.16  # inches: one IEEE column, both columns
APPENDIX_RC = {"font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
               "mathtext.fontset": "stix", "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 7,
               "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "pdf.fonttype": 42,
               "ps.fonttype": 42, "text.color": INK, "axes.labelcolor": INK, "hatch.linewidth": 0.5}
INPUT_LABELS = {"5min": "5 min", "1h": "1 h", "1d": "1 d", "all": "All three", "oracle": "Perfect"}


def _panel(ax, title: str | None = None, quantity: str | None = None, grid: str = "y", dx: float = -10,
           reserve: bool = False) -> None:
    """Main-text look: no top or right spine, hairline grid, `quantity` in grey above the axes, `title` above it
    (both `dx` points left of the axes; `reserve`: leave the quantity's line empty, so titles in a row line up)."""
    ax.grid(axis=grid, color=HAIR, lw=0.3)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(color=AXIS, linewidth=0.6)
    ax.tick_params(colors=AXIS, labelcolor=INK, length=2.5, width=0.5)
    y = 5
    if quantity:
        ax.annotate(quantity, (0, 1), xycoords="axes fraction", xytext=(dx, y), textcoords="offset points",
                    ha="left", va="bottom", color=AXIS, fontsize=6.5)
    if quantity or reserve:
        y += 10
    if title:
        ax.annotate(title, (0, 1), xycoords="axes fraction", xytext=(dx, y), textcoords="offset points",
                    ha="left", va="bottom", color=INK, fontsize=7)


def _save(fig, out: Path, records: list[dict] | pd.DataFrame, plt) -> None:
    """<out>.pdf (vector, fonts embedded, for LaTeX), <out>.png (preview) and <out>.csv (every number plotted)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.02, dpi=220)
    (records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)).to_csv(out.with_suffix(".csv"),
                                                                                     index=False)
    plt.close(fig)
    print(f"wrote {out.with_suffix('.pdf').relative_to(ROOT)} and .png, .csv")


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def delay_title(d: str) -> str:
    sleep, wake = d.split("/")
    return "no delays" if d == "0/0" else f"delays {sleep}/{wake} min"


# ----------------------------------------------------------------------------------------- main-text figures

def traffic_figure(out: Path, width: float = COLUMN, height: float = 1.6) -> None:
    """
    The dataset figure: total SWITCH traffic (hourly mean of the sum over every directed link) with the ETH calendar
    shaded (winter break, exams, lectures; the weekend between exams and lectures stays white). Reads
    data/isp/switch_loads.parquet.
    """
    plt = _pyplot()
    loads = pd.read_parquet(ROOT / "data/isp/switch_loads.parquet")
    total = loads.sum(axis=1).iloc[:-1]  # the last step is 0 (end of the data)
    total.index = total.index.tz_convert("Europe/Zurich").tz_localize(None)
    hourly = total.resample("1h").mean()
    phases = [("break", "2023-12-29", "2024-01-15"), ("exams", "2024-01-15", "2024-02-17"),
              ("lectures", "2024-02-19", "2024-03-14")]
    import matplotlib.dates as mdates

    with plt.rc_context(APPENDIX_RC):
        fig, ax = plt.subplots(figsize=(width, height))
        for label, start, end in phases:
            start, end = pd.Timestamp(start), pd.Timestamp(end)
            ax.axvspan(start, end, color=BANDS[label], lw=0)
            ax.text(start + (end - start) / 2, 1080, label, ha="center", va="top", color=C_LABEL)
        ax.plot(hourly.index, hourly, lw=0.6, color=C_TRAFFIC)
        ax.set_ylim(0, 1100)
        ax.set_xlim(hourly.index[0], hourly.index[-1])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        _panel(ax, quantity="Total traffic (Gbit/s)")
        _save(fig, out, hourly.rename("traffic_gbps").rename_axis("hour").reset_index(), plt)


FIGURE_METRICS = {"lost": ("lost_pct", "Traffic lost (%)"), "reward": ("reward", "Reward per step"),
                  "asleep": ("asleep", "Links asleep (%)")}
LINES = [  # (controller in the Hypnos evaluations, legend label, style)
    ("Hypnos, Chronos q0.9 forecasts", "Hypnos + Chronos q0.9", dict(color=C_Q90, marker="o", lw=2.0, zorder=5)),
    ("Hypnos, Chronos q0.5 forecasts", "Hypnos + Chronos q0.5", dict(color=C_Q50, marker="s", lw=1.5, zorder=4)),
    ("Hypnos, oracle forecasts", "Hypnos + perfect forecast", dict(color=C_ORACLE, marker="^", lw=1.5, zorder=3)),
    # the two references are drawn thin and on top, so they stay visible where they coincide with a forecast line
    # (Hypnos alone with q0.5, perfect lookahead with q0.9)
    ("Hypnos", "Hypnos alone", dict(color=C_HYPNOS, marker="x", lw=1.0, zorder=4.5)),
    ("Hypnos, perfect lookahead", "Perfect lookahead", dict(color=INK, marker=None, lw=0.9, ls="--", zorder=6)),
]


def forecast_error() -> pd.DataFrame:
    """Under / over / total error (% of actual traffic) of the next-5-minute forecast on the test period: persistence
    (the load at t, row t - 1 of the oracle file, whose row t holds t + 1), the q0.5 file and the q0.9 file."""
    oracle = np.load(ORACLE, mmap_mode="r")
    actual = oracle[TEST[0]:TEST[1], 0].astype(np.float64)
    forecasts = {"Load at $t$": oracle[TEST[0] - 1:TEST[1] - 1, 0]}
    forecasts |= {label: np.load(chronos_file("5min", level), mmap_mode="r")[TEST[0]:TEST[1], 0]
                  for level, label in ((0.5, "Chronos q0.5"), (0.9, "Chronos q0.9"))}
    rows = []
    s = actual.sum()
    for label, fc in forecasts.items():
        fc = fc.astype(np.float64)
        rows.append({"forecast": label, "WAPE": 100 * np.abs(fc - actual).sum() / s,
                     "under": 100 * np.clip(actual - fc, 0, None).sum() / s,
                     "over": 100 * np.clip(fc - actual, 0, None).sum() / s})
    return pd.DataFrame(rows)


def figure(out: Path, delays: list[str], metric: str = "lost", width: float = COLUMN, height: float = 2.3) -> None:
    """
    The report's first figure: the less accurate Chronos forecast makes the better Hypnos controller. (a) Forecast
    error on SWITCH's test period (next 5 minutes, every directed link), split into under- and over-forecast, of the
    input of each Hypnos line in (b): the load at t (persistence, what Hypnos alone decides from), Chronos-2 q0.5 and
    q0.9. (b) Hypnos on the same test period driven by those inputs, against the traffic scale, one panel per delay
    setting (`delays`, sleep/wake minutes): Hypnos alone, with perfect forecasts, with Chronos q0.5 and q0.9, and
    with perfect lookahead (not run without delays).
    """
    plt = _pyplot()
    err = forecast_error()
    h = hypnos()
    column, label = FIGURE_METRICS[metric]
    unknown = set(delays) - set(h.delays)
    if unknown:
        raise SystemExit(f"no Hypnos runs for delays {sorted(unknown)}; have {sorted(set(h.delays))}")

    n = len(delays)
    with plt.rc_context(APPENDIX_RC):
        fig, axes = plt.subplots(1, 1 + n, figsize=(width, height),
                                 gridspec_kw={"width_ratios": [0.85 if n == 1 else 1.15] + [1.6] * n})
        records = []

        # (a) forecast error: grouped bars, colour = the Hypnos line in (b) that the forecast drives
        ax = axes[0]
        groups = ["WAPE", "under", "over"]
        bar_colours = {"Load at $t$": C_HYPNOS, "Chronos q0.5": C_Q50, "Chronos q0.9": C_Q90}
        x, w = np.arange(len(groups)), 0.27
        for i, (fc, colour) in enumerate(bar_colours.items()):
            vals = err.set_index("forecast").loc[fc, groups].to_numpy()
            bars = ax.bar(x + (i - 1) * w, vals, w, color=colour, edgecolor="white", linewidth=0.6, label=fc)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.0f}", ha="center", va="bottom", fontsize=5.5,
                        color=C_LABEL)
            records += [{"panel": "forecast error", "series": fc, "x": g, "value": v} for g, v in zip(groups, vals)]
        ax.set_xticks(x, ["Total", "Under", "Over"])
        ax.set_ylim(0, err[groups].to_numpy().max() * 1.75)  # headroom for the legend
        ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1, labelspacing=0.25, borderaxespad=0.1)
        _panel(ax, "(a) Forecast, next 5 min", "Error (% of traffic)")

        # (b) Hypnos per input against the traffic scale, one panel per delay setting
        for k, (ax, d) in enumerate(zip(axes[1:], delays)):
            sub = h[h.delays == d]
            for controller, name, st in LINES:
                s = sub[sub.controller == controller].sort_values("scale")
                if s.empty:
                    continue
                cross = st["marker"] == "x"  # a cross has no face: drawn in the line colour, not with a white edge
                ax.plot(s.scale, s[column], label=name, color=st["color"], marker=st["marker"],
                        ms=3.5 if cross else 4, mew=1.0 if cross else 0.6, mec=st["color"] if cross else "white",
                        ls=st.get("ls", "-"), lw=st["lw"], zorder=st["zorder"], clip_on=False)
                records += [{"panel": f"Hypnos {d}", "series": name, "x": sc, "value": v}
                            for sc, v in zip(s.scale, s[column])]
            scales = sorted(sub.scale.unique())
            ax.set_xticks(scales, [f"×{v:g}" for v in scales])
            ax.set_xlabel("Traffic scale")
            letter = "b" if n == 1 else f"b{k + 1}"
            _panel(ax, f"({letter}) Hypnos, {delay_title(d)}", label)

        if metric != "reward":  # one y-range across the delay panels, so they compare at a glance
            top = max(ax.get_ylim()[1] for ax in axes[1:])
            for ax in axes[1:]:
                ax.set_ylim(0, top)

        handles, labels = axes[-1].get_legend_handles_labels()
        for ax in axes[1:-1]:  # a panel without perfect lookahead (0/0) may come last; take every label once
            for hd, lb in zip(*ax.get_legend_handles_labels()):
                if lb not in labels:
                    handles.append(hd), labels.append(lb)
        order = [name for _, name, _ in LINES if name in labels]
        handles = [handles[labels.index(o)] for o in order]
        fig.legend(handles, order, loc="lower center", ncol=3 if n == 1 else 5, frameon=False, handlelength=2.2,
                   columnspacing=1.0, bbox_to_anchor=(0.5, 0))
        fig.tight_layout(rect=(0, 0.17 if n == 1 else 0.1, 1, 1), w_pad=1.0)
        _save(fig, out, records, plt)


def _main_grid(f: pd.DataFrame) -> pd.DataFrame:
    """Medians per (delays, scale) of all `main` runs with the 64×64 MLP, every forecast input and seed pooled
    (RESULTS.md section 5)."""
    cols = [f"{k}_{m}" for k in ("hyp", "bc", "ppo") for m in ("asleep", "lost", "sw")]
    return f[f.group == "main"].groupby(["delays", "scale"])[cols].median()


def controllers_figure(out: Path, scale: float = 2.0, width: float = COLUMN, height: float = 2.2) -> None:
    """
    Every controller at one traffic scale: traffic lost on the test period per sleep/wake delay setting, for Hypnos
    alone, Hypnos + Chronos q0.9, perfect lookahead (not run without delays), the clone of Hypnos and PPO fine-tuned
    from it (clone and PPO: medians of section 5).
    """
    plt = _pyplot()
    h = hypnos()
    h = h[h.scale == scale].pivot(index="delays", columns="controller", values="lost_pct")
    g = _main_grid(load().query("done")).xs(scale, level="scale")
    df = pd.DataFrame({"Hypnos alone": h["Hypnos"], "Hypnos + Chronos q0.9": h["Hypnos, Chronos q0.9 forecasts"],
                       "Perfect lookahead": h["Hypnos, perfect lookahead"], "Clone of Hypnos": g.bc_lost,
                       "PPO": g.ppo_lost}).loc[DELAY_ORDER]
    series = [  # the clone is hatched grey: a copy of Hypnos
        ("Hypnos alone", dict(color=C_HYPNOS)),
        ("Hypnos + Chronos q0.9", dict(color=C_Q90)),
        ("Perfect lookahead", dict(color="white", edgecolor=INK, linewidth=0.6)),
        ("Clone of Hypnos", dict(color="white", edgecolor=C_HYPNOS, hatch="//////", linewidth=0.6)),
        ("PPO", dict(color=C_PPO)),
    ]
    with plt.rc_context(APPENDIX_RC):
        fig, ax = plt.subplots(figsize=(width, height))
        x = np.arange(len(df))
        w = 0.84 / len(series)
        for i, (label, st) in enumerate(series):
            vals = df[label].to_numpy()
            ok = ~np.isnan(vals)  # no perfect lookahead without delays
            ax.bar(x[ok] + (i - (len(series) - 1) / 2) * w, vals[ok], w, label=label, **st)
        ax.set_xticks(x, df.index)
        ax.set_xlabel("Sleep / wake delay (min)")
        ax.set_xlim(-0.55, len(df) - 0.45)
        _panel(ax, f"Traffic scale ×{scale:g}", "Traffic lost (%)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, handlelength=1.2,
                  columnspacing=1.0)
        _save(fig, out, df.rename_axis("delays").reset_index(), plt)


def ppo_figure(out: Path, scale: float = 2.0, width: float = COLUMN, height: float = 2.3) -> None:
    """
    What PPO trades. (a) Links asleep against traffic lost, one point per delay setting and traffic scale, for
    Hypnos alone, Hypnos + Chronos q0.9 and PPO. (b) Link state changes on the test period per delay setting at one
    traffic scale (log scale), for Hypnos alone, its clone and PPO (clone and PPO: medians of section 5).
    """
    plt = _pyplot()
    from matplotlib.ticker import LogLocator, NullFormatter

    g = _main_grid(load().query("done"))
    h = hypnos()
    q9 = h[h.controller == "Hypnos, Chronos q0.9 forecasts"]
    with plt.rc_context(APPENDIX_RC):
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(width, height), gridspec_kw={"width_ratios": [1, 1.45]})
        records = []

        # (a) trade-off: one point per (delays, scale)
        points = [
            ("Hypnos alone", g.hyp_asleep, g.hyp_lost, dict(color=C_HYPNOS, marker="x", s=12, linewidths=0.8)),
            ("Hypnos + Chronos q0.9", q9.asleep, q9.lost_pct,
             dict(color=C_Q90, marker="o", s=10, edgecolors="white", linewidths=0.4)),
            ("PPO", g.ppo_asleep, g.ppo_lost, dict(color=C_PPO, marker="^", s=13, edgecolors="white", linewidths=0.4)),
        ]
        for label, xs, ys, st in points:
            ax_a.scatter(xs, ys, label=label, zorder=3, clip_on=False, **st)
            records += [{"panel": "a", "series": label, "asleep %": a, "lost %": b} for a, b in zip(xs, ys)]
        ax_a.set_xlabel("Links asleep (%)")
        ax_a.set_ylim(0, None)
        _panel(ax_a, "(a) Sleep vs. loss", "Traffic lost (%)", grid="both")

        # (b) link state changes, log scale
        s = g.xs(scale, level="scale").loc[DELAY_ORDER]
        bars = [("Hypnos alone", "hyp_sw", dict(color=C_HYPNOS)),
                ("Clone of Hypnos", "bc_sw", dict(color="white", edgecolor=C_HYPNOS, hatch="//////", linewidth=0.6)),
                ("PPO", "ppo_sw", dict(color=C_PPO))]
        x = np.arange(len(s))
        w = 0.8 / len(bars)
        for i, (label, col, st) in enumerate(bars):
            ax_b.bar(x + (i - 1) * w, s[col], w, label=label if label == "Clone of Hypnos" else None, **st)
            records += [{"panel": "b", "series": label, "delays": d, "switches": v} for d, v in s[col].items()]
        ax_b.set_yscale("log")
        ax_b.set_ylim(100, 50000)
        ax_b.yaxis.set_minor_locator(LogLocator(subs="auto"))
        ax_b.yaxis.set_minor_formatter(NullFormatter())
        ax_b.set_xticks(x, s.index, fontsize=5.3)
        ax_b.set_xlabel("Sleep / wake delay (min)")
        _panel(ax_b, f"(b) Stability, ×{scale:g}", "Link state changes")

        handles, labels = ax_a.get_legend_handles_labels()
        hb, lb = ax_b.get_legend_handles_labels()
        order = ["Hypnos alone", "Hypnos + Chronos q0.9", "Clone of Hypnos", "PPO"]
        handles, labels = handles + hb, labels + lb
        fig.legend([handles[labels.index(o)] for o in order], order, loc="lower center", ncol=4, frameon=False,
                   handlelength=1.2, columnspacing=0.9, bbox_to_anchor=(0.5, 0))
        fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.2)
        _save(fig, out, records, plt)


# --------------------------------------------------------------------------------------- the appendix figures


def _p(x: pd.Series) -> str:
    p = pval(x)
    return "p –" if np.isnan(p) else "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"


def _symlog(ax, linthresh: float, ticks: list[float], axis: str = "y") -> None:
    """Symmetric log axis (linear within ±linthresh) with `ticks` written out, minus signs typeset."""
    from matplotlib.ticker import NullLocator

    (ax.set_yscale if axis == "y" else ax.set_xscale)("symlog", linthresh=linthresh, linscale=0.6)
    labels = [f"{t:g}".replace("-", "−") for t in ticks]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(ticks, labels)
    (ax.yaxis if axis == "y" else ax.xaxis).set_minor_locator(NullLocator())


def _forecast_inputs(f: pd.DataFrame, plt) -> tuple:
    """PPO with each forecast input against PPO without forecasts: test reward difference of every run matched on
    delays, scale and seed (64×64 MLP). Top row: the delays with every input; bottom row: the short delays, run with
    all three Chronos inputs and with perfect forecasts only."""
    main_ = f[f.group == "main"]
    every = ["0/0", "10/15", "10/60"]
    short = [d for d in DELAY_ORDER if d not in every]
    fig = plt.figure(figsize=(7.0, 3.9))
    rows = fig.add_gridspec(2, 1, hspace=1.05, left=0.06, right=0.99, top=0.9, bottom=0.17)
    top, bottom = rows[0].subgridspec(1, 3, wspace=0.08), rows[1].subgridspec(1, 5, wspace=0.12)
    axes = [fig.add_subplot(top[0, i]) for i in range(3)] + [fig.add_subplot(bottom[0, i]) for i in range(5)]
    rng = np.random.default_rng(0)
    records = []
    for k, (ax, d) in enumerate(zip(axes, every + short)):
        w = main_[main_.delays == d].pivot_table(index=["scale", "seed"], columns="forecasts", values="ppo_rew")
        cats = [c for c in INPUT_LABELS if c in w.columns]
        labels = []
        for i, c in enumerate(cats):
            r = (w[c] - w["none"]).dropna()
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(r)), r, s=9, color=C_ORACLE if c == "oracle" else C_Q90,
                       edgecolor="white", linewidth=0.3, zorder=3, clip_on=False)
            ax.hlines(r.median(), i - 0.3, i + 0.3, color=INK, lw=1.2, zorder=4)
            labels.append(f"{INPUT_LABELS[c]}\n{_p(r)}")
            records += [{"delays": d, "forecasts": c, "scale": sc, "seed": s, "delta_reward": v,
                         "median": r.median(), "p": pval(r)} for (sc, s), v in r.items()]
        ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
        ax.set_xticks(range(len(cats)), labels, fontsize=6)
        ax.set_xlim(-0.6, len(cats) - 0.4)
        _symlog(ax, 1, [-10, -1, 0, 1, 10])
        ax.set_ylim(-30, 30)
        first = k in (0, len(every))
        _panel(ax, f"({'abcdefgh'[k]}) {delay_title(d).capitalize()}",
               "Δ reward per step vs. no forecasts" if first else None, reserve=True)
        if not first:
            ax.tick_params(labelleft=False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=3.5, color=C_Q90, mec="white", mew=0.3),
               Line2D([], [], ls="", marker="o", ms=3.5, color=C_ORACLE, mec="white", mew=0.3),
               Line2D([], [], color=INK, lw=1.2)]
    fig.legend(handles, ["Chronos q0.9 forecasts (one run per scale and seed)", "Perfect forecasts",
                         "Median over runs"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    return fig, records


def _reward_settings(f: pd.DataFrame, h: pd.DataFrame, plt) -> tuple:
    """Reward settings and forecast quantile at the reference point (delays 10/15, scales ×2 and ×3, all three
    forecast inputs): links asleep, traffic lost and link state changes of each run on the test period, with Hypnos
    alone and the clone of Hypnos as references. Reward is left out: it is not comparable across λ."""
    ref = f[(f.delays == "10/15") & f.scale.isin([2, 3])]
    main_all = ref[(ref.group == "main") & (ref.forecasts == "all")]
    ppo = dict(marker="^", color=C_PPO, edgecolor="white", linewidth=0.3, s=16)
    rows = [  # (label, runs or None for Hypnos, metric prefix, style)
        ("Hypnos alone", None, None, dict(marker="x", color=C_HYPNOS, linewidth=0.8, s=14)),
        ("Clone of Hypnos", main_all, "bc", dict(marker="s", facecolor="white", edgecolor=C_HYPNOS, linewidth=0.6,
                                                 s=12)),
        (r"PPO (default: $\lambda=1000$, flap 12, q0.9)", main_all, "ppo", ppo),
        ("PPO, forecasts at q0.5", ref[(ref.group == "main") & (ref.forecasts == "all-q50")], "ppo", ppo),
        (r"PPO, $\lambda=100$", ref[ref.group == "lam100"], "ppo", ppo),
        (r"PPO, $\lambda=10^4$", ref[ref.group == "lam10000"], "ppo", ppo),
        (r"PPO, $\lambda=10^5$", ref[ref.group == "lam100000"], "ppo", ppo),
        ("PPO, no flap penalty", ref[ref.group == "flap0"], "ppo", ppo),
    ]
    metrics = [("asleep", "asleep", "Links asleep (%)"), ("lost", "lost_pct", "Traffic lost (%)"),
               ("sw", "switches", "Link state changes")]
    hyp = h[(h.delays == "10/15") & (h.controller == "Hypnos")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.5), sharey=True,
                             gridspec_kw={"hspace": 0.5, "wspace": 0.12, "left": 0.25, "right": 0.99, "top": 0.9,
                                          "bottom": 0.04})
    records = []
    for r_, scale in enumerate([2, 3]):
        for c, (short, hcol, name) in enumerate(metrics):
            ax = axes[r_, c]
            for i, (label, runs, prefix, st) in enumerate(rows):
                y = len(rows) - 1 - i
                if runs is None:
                    v = hyp.loc[hyp.scale == scale, hcol].to_numpy()
                else:
                    v = runs.loc[runs.scale == scale, f"{prefix}_{short}"].dropna().to_numpy()
                ax.scatter(v, np.full(len(v), y), zorder=3, clip_on=False, **st)
                if len(v) > 1:
                    ax.plot([np.median(v)] * 2, [y - 0.32, y + 0.32], color=INK, lw=1.0, zorder=4)
                records += [{"scale": scale, "metric": name, "setting": label, "value": x} for x in v]
            if short == "sw":
                ax.set_xscale("log")
            ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
            ax.set_ylim(-0.6, len(rows) - 0.4)
            _panel(ax, f"({'abcdef'[3 * r_ + c]}) {name}, traffic ×{scale}", grid="x", dx=0)
    return fig, records


def _policy_size(f: pd.DataFrame, plt) -> tuple:
    """Larger MLPs against the 64×64 MLP: test difference of every run matched on delays, scale, forecast input and
    seed, as a box (quartiles, whiskers at 1.5 IQR) over the runs."""
    mlp = f[f.variant == "main"]
    w = mlp.pivot_table(index=["delays", "scale", "forecasts", "seed"], columns="hidden", values=["ppo_rew", "ppo_lost"])
    sizes = [s for s in SIZE_ORDER[1:] if s in w["ppo_rew"].columns]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.2), gridspec_kw={"wspace": 0.45, "left": 0.12, "right": 0.99,
                                                                     "top": 0.82, "bottom": 0.25})
    rng = np.random.default_rng(0)
    records = []
    for k, (ax, col, quantity, lin, ticks) in enumerate(zip(
            axes, ["ppo_rew", "ppo_lost"], ["Δ per step, larger − 64×64", "Δ percentage points, larger − 64×64"],
            [1, 0.1],
            [[-100, -10, -1, 0, 1, 10], [-1, -0.1, 0, 0.1, 1, 10]])):
        data = [(w[col][s] - w[col]["64x64"]).dropna() for s in sizes]
        ax.boxplot(data, positions=range(len(sizes)), widths=0.5, showfliers=False, whis=1.5,
                   medianprops=dict(color=INK, lw=1.2), boxprops=dict(color=AXIS, lw=0.6),
                   whiskerprops=dict(color=AXIS, lw=0.6), capprops=dict(color=AXIS, lw=0.6))
        for i, r in enumerate(data):
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(r)), r, s=4, color=C_PPO, alpha=0.6, linewidth=0, zorder=3)
            records += [{"quantity": quantity, "hidden": sizes[i], "delays": dl, "scale": sc, "forecasts": fo,
                         "seed": se, "delta": v, "median": r.median(), "p": pval(r)} for (dl, sc, fo, se), v in r.items()]
        ax.axhline(0, color=AXIS, lw=0.6, zorder=1)
        ax.set_xticks(range(len(sizes)), [f"{s.replace('x', '×')}\n{len(r)} pairs\n{_p(r)}"
                                          for s, r in zip(sizes, data)], fontsize=5.5)
        _symlog(ax, lin, ticks)
        _panel(ax, f"({'ab'[k]}) {('Reward', 'Traffic lost')[k]}", quantity)
    return fig, records


def _init_gnn(f: pd.DataFrame, h: pd.DataFrame, plt) -> tuple:
    """(a) Validation reward per step during PPO at delays 10/15, ×2, no forecasts, one line per seed: the 64×64 MLP
    started from the clone of Hypnos, the same MLP from random weights, and the GATv2 policy started from its clone.
    (b) Test links asleep and traffic lost of every run from scratch (delays 0/0, 10/15, 10/60, every scale, no
    forecasts), of the runs from the clone in the same cells, of every finished GATv2 run, and of Hypnos alone."""
    from matplotlib.ticker import NullLocator

    cell = (f.delays == "10/15") & (f.scale == 2) & (f.forecasts == "none")
    styles = {"main": ("PPO, MLP from the clone", C_PPO, "^"), "scratch": ("PPO, MLP from scratch", C_Q50, "s"),
              "pyg": ("PPO, GATv2 from its clone", C_ORACLE, "D")}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"wspace": 0.18, "left": 0.06, "right": 0.99,
                                                                     "top": 0.84, "bottom": 0.27})
    records = []
    ax = axes[0]
    for group, (label, colour, marker) in styles.items():
        for _, run in f[cell & (f.group == group)].iterrows():
            z = np.load(SWEEP / run.dir / "evaluations.npz")
            v = z["results"][:, 0] / z["ep_lengths"][:, 0]
            ax.plot(z["timesteps"], v, color=colour, lw=0.9, clip_on=False, zorder=3)
            ax.plot(z["timesteps"][-1:], v[-1:], color=colour, marker=marker, ms=3.2, mec="white", mew=0.3,
                    ls="", label=label, clip_on=False, zorder=4)
            records += [{"panel": "validation", "series": label, "seed": run.seed, "steps": t, "value": x}
                        for t, x in zip(z["timesteps"], v)]
    ax.set_xscale("log")
    ax.set_xlim(1.5e4, 1.2e6)
    ax.set_xticks([2e4, 5e4, 1e5, 2e5, 5e5, 1e6], ["20k", "50k", "100k", "200k", "500k", "1M"])
    ax.xaxis.set_minor_locator(NullLocator())
    _symlog(ax, 1, [-100, -20, -10, -5, -2, -1, 0])
    ax.set_ylim(-120, 0.5)
    ax.set_xlabel("Training steps (marker: last validation)")
    _panel(ax, "(a) Training, delays 10/15 min, traffic ×2, no forecasts", "Validation reward per step")

    ax = axes[1]
    sc = f[f.group == "scratch"]
    cells = set(zip(sc.delays, sc.scale))
    clone = f[(f.group == "main") & (f.forecasts == "none") & np.array([c in cells for c in zip(f.delays, f.scale)])]
    hyp = h[(h.controller == "Hypnos") & np.array([c in cells for c in zip(h.delays, h.scale)])]
    ax.scatter(hyp.asleep, hyp.lost_pct, marker="x", color=C_HYPNOS, s=14, linewidth=0.8, label="Hypnos alone",
               zorder=3)
    records += [{"panel": "test", "series": "Hypnos alone", "delays": r.delays, "scale": r.scale,
                 "asleep": r.asleep, "lost": r.lost_pct} for r in hyp.itertuples()]
    for group, runs in (("main", clone), ("scratch", sc), ("pyg", f[f.group == "pyg"])):
        label, colour, marker = styles[group]
        ax.scatter(runs.ppo_asleep, runs.ppo_lost, marker=marker, color=colour, s=14, edgecolor="white",
                   linewidth=0.3, label=label, zorder=4, clip_on=False)
        records += [{"panel": "test", "series": label, "delays": r.delays, "scale": r.scale, "seed": r.seed,
                     "forecasts": r.forecasts, "asleep": r.ppo_asleep, "lost": r.ppo_lost} for r in runs.itertuples()]
    _symlog(ax, 1, [0, 0.5, 1, 2, 5, 10, 20, 50])
    ax.set_ylim(0, 60)
    ax.set_xlim(-1, 42)
    ax.set_xlabel("Links asleep (%)")
    _panel(ax, "(b) Test, delays 0/0, 10/15, 10/60, every traffic scale", "Traffic lost (%)", grid="both")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0))
    return fig, records


def _forecast_models(fc: pd.DataFrame, plt) -> tuple:
    """Forecasting study on SWITCH: WAPE on the link loads of every model, forecasting the link loads directly or the
    OD matrix mapped onto the links, one panel per step length (horizon one hour); dotted: persistence (links)."""
    models = [m for m in FC_MODELS if m in set(fc.model)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True, sharex=True,
                             gridspec_kw={"wspace": 0.1, "left": 0.11, "right": 0.99, "top": 0.84, "bottom": 0.27})
    records = []
    for k, (ax, minutes) in enumerate(zip(axes, (5, 10, 60))):
        sub = fc[fc.minutes == minutes].pivot_table(index="model", columns="form", values="wape", aggfunc="first")
        for i, m in enumerate(models):
            y = len(models) - 1 - i
            link, od = (sub.loc[m].get(form, np.nan) if m in sub.index else np.nan for form in ("link", "od"))
            if np.isfinite(link) and np.isfinite(od):
                ax.plot([link, od], [y, y], color=HAIR, lw=1.2, zorder=2)
            ax.scatter([link], [y], marker="o", color=C_Q90, s=16, edgecolor="white", linewidth=0.3, zorder=3,
                       label="Forecast link loads")
            ax.scatter([od], [y], marker="s", color=C_Q50, s=14, edgecolor="white", linewidth=0.3, zorder=3,
                       label="Forecast OD matrix, map onto links")
            records += [{"minutes": minutes, "model": FC_MODELS[m], "form": form, "wape": v}
                        for form, v in (("link", link), ("od", od)) if np.isfinite(v)]
        ax.axvline(sub.loc["persistence", "link"], color=AXIS, lw=0.6, ls=":", zorder=1)
        ax.set_yticks(range(len(models)), [FC_MODELS[m] for m in models][::-1])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_xlabel("WAPE on link loads (%)")
        _panel(ax, f"({'abc'[k]}) {minutes}-minute steps", grid="x", dx=0)
    handles, labels = axes[0].get_legend_handles_labels()
    keep = dict(zip(labels, handles))
    fig.legend(keep.values(), keep.keys(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0))
    return fig, records


def _quantiles(fc: pd.DataFrame, plt) -> tuple:
    """Chronos-2 on SWITCH (5-minute steps, horizon one hour) scored at four quantile levels of one forecast: WAPE
    split into under- and over-forecast, and the weighted quantile loss at 0.9 (all in % of the actual traffic)."""
    levels = FC_QUANTILES
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.3), sharey=True,
                             gridspec_kw={"wspace": 0.12, "left": 0.1, "right": 0.99, "top": 0.82, "bottom": 0.3})
    records = []
    for k, (ax, form, title) in enumerate(zip(axes, ("link", "od"), ("Forecast link loads", "Forecast OD matrix"))):
        row = fc[(fc.minutes == 5) & (fc.form == form) & (fc.model == "chronos")].iloc[0]
        x = np.arange(len(levels))
        under = np.array([row[f"q{q} under"] for q in levels])
        over = np.array([row[f"q{q} over"] for q in levels])
        wql = np.array([row[f"q{q} wQL 0.9"] for q in levels])
        ax.bar(x, under, 0.6, color=C_Q90, edgecolor="white", linewidth=0.5, label="Under-forecast")
        ax.bar(x, over, 0.6, bottom=under, facecolor="white", edgecolor=C_Q90, hatch="/////", linewidth=0.6,
               label="Over-forecast")
        ax.plot(x, wql, color=INK, marker="D", ms=2.8, lw=0.9, label="Quantile loss at 0.9", zorder=4)
        records += [{"form": form, "quantile": q, "under": u, "over": o, "wape": u + o, "wql_90": w}
                    for q, u, o, w in zip(levels, under, over, wql)]
        ax.set_xticks(x, levels)
        ax.set_xlabel("Quantile level")
        _panel(ax, f"({'ab'[k]}) {title}", "Error (% of traffic)" if k == 0 else None, reserve=True)
    handles, labels = axes[0].get_legend_handles_labels()
    handles, labels = handles[1:] + handles[:1], labels[1:] + labels[:1]
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0),
               columnspacing=1.0, handlelength=1.5)
    return fig, records


def appendix_figures(out: Path = OUT) -> None:
    """
    The appendix figures of the ablations on SWITCH, each <out>/appendix_<name>.pdf (vector, fonts embedded) and
    .csv (every number plotted): forecast_inputs (PPO with each forecast input against none), reward_settings (λ,
    flap penalty and forecast quantile at the reference point), policy_size (larger MLPs against 64×64), init_gnn
    (PPO without cloning Hypnos, and the GATv2 policy), forecast_models (every forecasting model, link loads against
    OD matrix, per step length) and quantiles (Chronos-2 at quantile levels 0.5 to 0.95).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load()
    f = d[d.done].copy()
    h = hypnos()
    fc = forecast_runs()
    fc = fc[fc.network == "switch"]
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(APPENDIX_RC):
        for name, (fig, records) in (("forecast_inputs", _forecast_inputs(f, plt)),
                                     ("reward_settings", _reward_settings(f, h, plt)),
                                     ("policy_size", _policy_size(f, plt)),
                                     ("init_gnn", _init_gnn(f, h, plt)),
                                     ("forecast_models", _forecast_models(fc, plt)),
                                     ("quantiles", _quantiles(fc, plt))):
            path = out / f"appendix_{name}"
            fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.02)
            pd.DataFrame(records).to_csv(path.with_suffix(".csv"), index=False)
            plt.close(fig)
            print(f"wrote {path.with_suffix('.pdf')} and .csv")


def main() -> None:
    report()
    traffic_figure(OUT / "fig_traffic")
    figure(OUT / "forecast_decision", ["10/60"])  # one column
    figure(OUT / "forecast_decision_5-10", ["5/10"])
    figure(OUT / "forecast_decision_wide", ["0/0", "10/15", "10/60"], width=WIDE)  # full width
    controllers_figure(OUT / "controllers")
    ppo_figure(OUT / "ppo")
    appendix_figures()


if __name__ == "__main__":
    main()
