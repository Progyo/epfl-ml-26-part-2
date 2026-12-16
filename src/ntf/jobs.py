"""
Every job behind the report's results, each with an id. `python main.py <part> list` prints a part's jobs with their
exact commands, `python main.py <part> train ID` runs one (scripts/slurm runs them as Slurm arrays). Parts:

forecast  The forecasting study (ntf.evaluation.forecasting): every model x {SWITCH, SURF} x {5, 10, 60 min} x {link,
          OD}, except GLSTaGAT on link matrices (it rebuilds OD matrices from router totals) and ODformer on SURF (one
          window of its token grid does not fit in GPU memory), each trained on the training split, chosen on the
          validation split and scored on the test split. Job id = model << 4 | network << 3 | minutes << 1 | form
          (indices into MODELS, NETWORKS, MINUTES, FORMS). Then, from id 128: the Abilene check of four models
          against their papers (ntf.evaluation.literature), and the forecasts the RL controllers observe
          (ntf.rl.forecasts). GPU jobs; the RL sweep needs the last three first.
rl        The SWITCH link-sleep sweep (ntf.rl.train): see RL_FIELDS for the job id and rl_ids for the groups of runs.
          CPU jobs (1 CPU, 2 for the GATv2 policy), up to 14 hours each.
hypnos    Hypnos and its variants that decide from what comes (perfect lookahead, forecasts) on the sweep's test span
          (ntf.evaluation.hypnos), for every demand scale and delay of the sweep. Job id = scale << 3 | delays. CPU.

Outputs go to experiments/ (gitignored): experiments/forecast_runs/<network>/<minutes>min/<form>/<model>/,
experiments/literature/<protocol>-<model>/, experiments/rl_runs/forecasts/, experiments/rl_runs/switch-sweep/<run>/
and experiments/rl_runs/hypnos/. Downloaded results unpack into the same places (README).
"""
import itertools
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Job:
    id: int
    name: str
    module: str  # run as python -m <module> <args>
    args: tuple[str, ...]
    out: str  # its run directory or output file, relative to the repo folder
    done: str  # the file that exists once the job has finished, relative to the repo folder
    score: tuple[str, ...] | None = None  # arguments that score its saved model(s) again instead of training

    def command(self, score: bool = False) -> list[str]:
        return ["python", "-m", self.module, *(self.score if score else self.args)]


# ------------------------------------------------ forecasting study -------------------------------------------

MODELS = ("persistence", "seasonal_naive", "chronos", "ttm", "gru", "mpgcn", "glstagat", "odformer")
NETWORKS = ("switch", "surf")
MINUTES = (5, 10, 60)
FORMS = ("link", "od")
CAP_MINUTES = {"gru": (150, 90, 45), "mpgcn": (150, 100, 50), "glstagat": (90, 60, 30), "odformer": (300, 240, 150)}
ODFORMER_ROUND = 50
OPTIONS = {
    "gru": dict(batch=32, micro_batch=32, eval_batch=64, steps_per_epoch=0, train_val_windows=256),
    "mpgcn": dict(batch=4, micro_batch=4, eval_batch=8, steps_per_epoch=0, train_val_windows=128),
    "glstagat": dict(batch=32, micro_batch=32, eval_batch=64, steps_per_epoch=0, train_val_windows=512,
                     max_epochs=2000),
    "odformer": dict(batch=16, micro_batch=16, eval_batch=4, steps_per_epoch=ODFORMER_ROUND, train_val_windows=32,
                     max_epochs=1000),
}
CHRONOS_QUANTILES = ("0.5", "0.8", "0.9", "0.95")  # Chronos-2 also scores these quantile levels of its forecast
LITERATURE = [("gru", "gru"), ("glstagat", "glstagat"), ("odformer", "odformer"), ("odformer", "mpgcn")]
RL_INPUTS = ["5min", "segments", "oracle"]  # ntf.rl.forecasts


def study_job(model: str, network: str, minutes: int, form: str) -> Job:
    code = MODELS.index(model) << 4 | NETWORKS.index(network) << 3 | MINUTES.index(minutes) << 1 | FORMS.index(form)
    common = ["--network", network, "--minutes", str(minutes), "--form", form, "--model", model]
    args = common + ["--then-test"]
    if model in CAP_MINUTES:
        cap = CAP_MINUTES[model][MINUTES.index(minutes)] * (0.5 if network == "surf" else 1.0)
        args += ["--max-minutes", f"{cap:g}"]
    for key, value in OPTIONS.get(model, {}).items():
        args += ["--" + key.replace("_", "-"), str(value)]
    scored = ["--val-windows", "64"] if network == "surf" and form == "od" else []  # 213,444 OD cells per window
    quantiles = ["--quantiles", *CHRONOS_QUANTILES] if model == "chronos" else []
    out = f"experiments/forecast_runs/{network}/{minutes}min/{form}/{model}"
    return Job(code, f"{model}-{network}-{minutes}min-{form}", "ntf.evaluation.forecasting",
               tuple(args + scored + quantiles), out, f"{out}/test.json",
               tuple(common + ["--split", "test"] + scored + quantiles))


def forecast_jobs() -> list[Job]:
    jobs = [study_job(model, network, minutes, form) for model in MODELS
            for network in (("switch",) if model == "odformer" else NETWORKS) for minutes in MINUTES
            for form in (("od",) if model == "glstagat" else FORMS)]
    for k, (protocol, model) in enumerate(LITERATURE):
        out = f"experiments/literature/{protocol}-{model}"
        args = ("--protocol", protocol, "--model", model, "--max-minutes", "75",
                "--test-windows", "256" if protocol == "odformer" else "1024")
        jobs.append(Job(128 + k, f"literature-{protocol}-{model}", "ntf.evaluation.literature", args, out,
                        f"{out}/result.json"))
    from ntf.rl.forecasts import ORACLE, chronos_file  # the files each RL forecast job writes last

    done = {"5min": chronos_file("5min", 0.95), "segments": chronos_file("1d", 0.95), "oracle": ORACLE}
    for k, what in enumerate(RL_INPUTS):
        jobs.append(Job(132 + k, f"rl-forecasts-{what}", "ntf.rl.forecasts", (what,), "experiments/rl_runs/forecasts",
                        str(done[what].relative_to(ROOT))))
    return sorted(jobs, key=lambda job: job.id)


# ----------------------------------------------------- RL sweep ---------------------------------------------- 

RL_SWEEP = "experiments/rl_runs/switch-sweep"
RL_DATES = ("2024-02-05", "2024-02-26", "2024-03-04")  # train from, validate from, test from (to 13 Mar)
VARIANTS = [  # (name, policy, cloning, extra train.py arguments, what it changes)
    ("main", "mlp", "hypnos", "", "the main method: Hypnos cloned (BC + DAgger), then PPO; MLP, lam 1000, flap 12"),
    ("scratch", "mlp", "none", "", "PPO without cloning Hypnos first"),
    ("lam100", "mlp", "hypnos", "--lam 100", "loss weight lam 100"),
    ("lam10000", "mlp", "hypnos", "--lam 10000", "loss weight lam 10,000"),
    ("lam100000", "mlp", "hypnos", "--lam 100000", "loss weight lam 100,000"),
    ("flap0", "mlp", "hypnos", "--flap 0", "no flap penalty"),
    ("pyg", "pyg", "hypnos", "", "PyTorch Geometric GATv2 policy (2 CPUs)"),
]
SCALES = [1, 1.5, 2, 3, 4]
DELAYS = [(0, 0), (10, 15), (10, 60), (0, 5), (0, 10), (5, 5), (5, 10), (5, 15)]  # (sleep, wake) minutes
INPUTS = ["none", "5min", "1h", "1d", "all", "all-q50", "oracle"]  # forecasts observed (rl_forecasts)
SEEDS = [0, 1, 2]
SIZES = [(64, 64), (256, 256), (512, 512), (256, 256, 256)]  # MLP hidden layers, actor and critic alike
# Bit fields of the job id, lowest first:
#   id = delays_high << 15 | size << 13 | variant << 10 | scale << 7 | delays << 5 | forecasts << 2 | seed.
# The delays index is delays + 4 * delays_high (bit 15 was added with the short delays, so older ids kept 0 there).
RL_FIELDS = [("seed", 2, SEEDS), ("forecasts", 3, INPUTS), ("delays", 2, DELAYS), ("scale", 3, SCALES),
             ("variant", 3, VARIANTS), ("size", 2, SIZES), ("delays_high", 1, [0, 1])]
RL_COMMON = ("--network switch --dates {} {} {} --timesteps 1000000 --eval-every 20000 --patience 10 --min-evals 10 "
             "--extra-loss --flap 12 --lam 1000 --route-cache-mb 256").format(*RL_DATES)
MAX_HOURS = {"mlp": 14, "pyg": 20}  # hours of PPO before --max-hours stops it (Slurm limits: 16 h and 22 h)


def rl_forecasts(inputs: str) -> list[str]:
    """The forecast files a run observes, joined in this order (ntf.rl.forecasts; q0.9 unless named)."""
    from ntf.rl.forecasts import ORACLE, chronos_file

    if inputs == "none":
        return []
    if inputs == "oracle":
        return [str(ORACLE.relative_to(ROOT))]
    level = 0.5 if inputs == "all-q50" else 0.9
    parts = ["5min", "1h", "1d"] if inputs.startswith("all") else [inputs]
    return [str(chronos_file(part, level).relative_to(ROOT)) for part in parts]


def rl_encode(**index) -> int:
    k = index.pop("delays", 0)
    index["delays"], index["delays_high"] = k & 3, k >> 2
    code, shift = 0, 0
    for name, bits, values in RL_FIELDS:
        k = index.get(name, 0)
        assert 0 <= k < min(len(values), 2 ** bits)
        code |= k << shift
        shift += bits
    return code


def rl_decode(code: int) -> dict:
    """Job id -> index of each setting."""
    out, shift = {}, 0
    for name, bits, values in RL_FIELDS:
        out[name] = (code >> shift) & (2 ** bits - 1)
        if out[name] >= len(values):
            raise ValueError(f"job id {code}: {name} index {out[name]} does not exist")
        shift += bits
    out["delays"] += 4 * out.pop("delays_high")
    if out["delays"] >= len(DELAYS):
        raise ValueError(f"job id {code}: delays index {out['delays']} does not exist")
    return out


def rl_ids() -> list[int]:
    """Every job id of the sweep, sorted."""
    v = {name: i for i, (name, *_) in enumerate(VARIANTS)}
    f = {name: i for i, name in enumerate(INPUTS)}
    scales, seeds, grid = range(len(SCALES)), range(len(SEEDS)), range(3)  # grid: delays none, 10/15, 10/60
    reference = [(s, DELAYS.index((10, 15)), e) for s in (SCALES.index(2), SCALES.index(3)) for e in seeds]
    ids = []
    # Main grid: every scale, the three main delays, no forecasts / each resolution / all three (q0.9) / perfect ones.
    ids += [rl_encode(variant=v["main"], scale=s, delays=d, forecasts=f[x], seed=e) for s, d, x, e in
            itertools.product(scales, grid, ["none", "5min", "1h", "1d", "all", "oracle"], seeds)]
    # No cloning.
    ids += [rl_encode(variant=v["scratch"], scale=s, delays=d, forecasts=f["none"], seed=e)
            for s, d, e in itertools.product(scales, grid, seeds)]
    # One setting changed at the reference point (x2 and x3, delays 10/15, all three forecasts).
    ids += [rl_encode(variant=v["main"], scale=s, delays=d, forecasts=f["all-q50"], seed=e) for s, d, e in reference]
    for name in ("lam100", "lam10000", "lam100000", "flap0"):
        ids += [rl_encode(variant=v[name], scale=s, delays=d, forecasts=f["all"], seed=e) for s, d, e in reference]
    ids += [rl_encode(variant=v["pyg"], scale=s, delays=d, forecasts=f[x], seed=e)
            for s, d, e in reference for x in ("none", "all")]
    # MLP size: the larger sizes at delays 10/15 without forecasts and with all three; 256x256 also with perfect
    # forecasts at 10/15 and with none, all three and perfect ones at 10/60.
    ids += [rl_encode(size=z, variant=v["main"], scale=s, delays=DELAYS.index((10, 15)), forecasts=f[x], seed=e)
            for z in range(1, len(SIZES)) for s in scales for x in ("none", "all") for e in seeds]
    ids += [rl_encode(size=1, variant=v["main"], scale=s, delays=DELAYS.index(d), forecasts=f[x], seed=e)
            for s in scales for d, x in [((10, 15), "oracle"), ((10, 60), "none"), ((10, 60), "all"),
                                         ((10, 60), "oracle")] for e in seeds]
    # Short delays, 64x64 and 256x256, no forecasts / all three / perfect ones.
    ids += [rl_encode(size=z, variant=v["main"], scale=s, delays=DELAYS.index(d), forecasts=f[x], seed=e)
            for z in (0, 1) for d in DELAYS[3:] for x in ("none", "all", "oracle") for s in scales for e in seeds]
    assert len(set(ids)) == len(ids)
    return sorted(ids)


def rl_settings(code: int) -> dict:
    i = rl_decode(code)
    variant, policy, imitate, extra, _ = VARIANTS[i["variant"]]
    (sleep, wake), scale, size = DELAYS[i["delays"]], SCALES[i["scale"]], SIZES[i["size"]]
    return {"id": code, "variant": variant, "scale": scale, "sleep_min": sleep, "wake_min": wake,
            "forecasts": INPUTS[i["forecasts"]], "seed": SEEDS[i["seed"]], "policy": policy, "imitate": imitate,
            "lam": int(extra.split()[1]) if extra.startswith("--lam") else 1000,
            "flap": int(extra.split()[1]) if extra.startswith("--flap") else 12,
            "hidden": "x".join(map(str, size)) if policy == "mlp" else "", "size": i["size"], "extra": extra}


def rl_job(code: int) -> Job:
    s = rl_settings(code)
    size = f"-h{s['hidden']}" if s["size"] else ""
    out = (f"{RL_SWEEP}/{code:04d}-{s['variant']}{size}-x{s['scale']:g}-d{s['sleep_min']}-{s['wake_min']}"
           f"-{s['forecasts']}-s{s['seed']}")
    args = (f"{RL_COMMON} --scale {s['scale']:g} --sleep-minutes {s['sleep_min']} --wake-minutes {s['wake_min']} "
            f"--imitate {s['imitate']} --policy {s['policy']} --seed {s['seed']} --max-hours {MAX_HOURS[s['policy']]} "
            f"{s['extra']}").split()
    files = rl_forecasts(s["forecasts"])
    if files:
        args += ["--forecasts", *files]
    if s["size"]:  # the default size (64x64) is SB3's own: those runs name none
        args += ["--net-arch", *map(str, SIZES[s["size"]])]
    args += ["--out", out]
    return Job(code, Path(out).name, "ntf.rl.train", tuple(args), out, f"{out}/test.json",
               tuple(args + ["--test-only"]))


def rl_jobs() -> list[Job]:
    """The sweep's jobs, the 1-CPU ones first (by id), then the 2-CPU GATv2 ones."""
    return sorted(map(rl_job, rl_ids()), key=lambda job: ("--policy pyg" in " ".join(job.args), job.id))


# ------------------------------------------- Hypnos with what comes ----------------------------------------


def hypnos_job(scale: int, delays: int) -> Job:
    sleep, wake = DELAYS[delays]
    out = f"experiments/rl_runs/hypnos/x{SCALES[scale]:g}-d{sleep}-{wake}.json"
    args = ("--scale", f"{SCALES[scale]:g}", "--sleep-minutes", str(sleep), "--wake-minutes", str(wake), "--out", out)
    return Job(scale << 3 | delays, Path(out).stem, "ntf.evaluation.hypnos", args, out, out)


def hypnos_jobs() -> list[Job]:
    return [hypnos_job(s, d) for s in range(len(SCALES)) for d in range(len(DELAYS))]


PARTS = {"forecast": forecast_jobs, "rl": rl_jobs, "hypnos": hypnos_jobs}


def find(part: str, code: int) -> Job:
    for job in PARTS[part]():
        if job.id == code:
            return job
    raise SystemExit(f"{part} has no job {code}: see python main.py {part} list")
