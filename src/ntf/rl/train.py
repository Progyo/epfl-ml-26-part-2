"""Train a PPO link-sleep controller (Stable-Baselines3) and compare it with Hypnos and with keeping every cable awake.

    python -m ntf.rl.train --network switch --dates 2024-02-05 2024-02-26 2024-03-04 --imitate hypnos \\
        --forecasts experiments/rl_runs/forecasts/switch-5min-link-chronos-k3-from2024-02-05-q90.npy --out DIR
    python -m ntf.rl.train ... --out DIR --test-only      # test the models saved in DIR again (score.json)

The sweep's runs are listed, with their exact arguments, by `python main.py rl list` (ntf.jobs).

The policy (--policy mlp: SB3's MLP, sized by --net-arch; pyg: the GATv2 network of ntf.rl.gnn) sees the all-on and
the rerouted utilisation at t, its sleep requests, how recently each cable switched (with --flap), each cable's actual
state under the simulator's delays, the time of day and, with --forecasts, the forecast utilisation: the forecast
files (ntf.rl.forecasts, (T, k, E) link loads in Gbit/s at scale 1) are joined along k and multiplied by --scale.
--dates splits the data: train from the first date (or 'first': the first step with forecasts), validate from the
second, test from the third to the end. With --imitate hypnos the policy is first cloned from Hypnos (behaviour
cloning + --dagger rounds of DAgger, ntf.rl.imitation; saved as bc_model.zip), then PPO fine-tunes it.

--sleep-minutes / --wake-minutes give the simulator its delays (a cable asked to sleep carries traffic that much
longer, one asked to wake carries nothing that much longer); every controller is scored under them.
--patience stops training once patience + 1 validations in a row, counted after --min-evals, did not beat the best
(SB3's StopTrainingOnNoModelImprovement), so --timesteps is an upper bound; --max-hours stops it after that much time.

The run directory gets names.json (the action order), observation.json, config.json, bc_model.zip, best_model.zip
(the best validation checkpoint), last_model.zip, evaluations.npz and test.json: how training went, the split and the
test scores of all on, Hypnos, the BC clone and PPO (ntf.evaluation.rollout). Load a policy with
ntf.model.rl_sleep.RLSleep.from_run(run_dir).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback, StopTrainingOnNoModelImprovement
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from ntf.data.dataset import NetworkData
from ntf.evaluation.rollout import rollout
from ntf.model.all_on import AllOn
from ntf.model.hypnos import Hypnos
from ntf.model.rl_sleep import RLSleep
from ntf.rl.environment import EnvConfig, LinkSleepEnv, build, isp_data
from ntf.rl.forecasts import load_forecasts
from ntf.rl.gnn import PygGNNPolicy, topology
from ntf.rl.imitation import clone, collect
from ntf.simulator import fast, simulator

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / "experiments" / "rl_runs"  # experiments/ is gitignored


class StopAfter(BaseCallback):
    """
    Stops training once `hours` of wall time have passed since it started, so that a job with a time limit still
    saves its models and runs the test.
    """

    def __init__(self, hours: float):
        super().__init__()
        self.hours, self.start, self.fired = hours, 0.0, False

    def _on_training_start(self) -> None:
        self.start = time.time()

    def _on_step(self) -> bool:
        if time.time() - self.start > self.hours * 3600:
            self.fired = True
            print(f"Stopping training after {self.hours:g} h (--max-hours)")
            return False
        return True


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--network", default="switch", choices=["switch", "surf"])
    p.add_argument("--dates", nargs=3, required=True, metavar=("TRAIN_START", "VAL_START", "TEST_START"),
                   help="UTC dates: train from TRAIN_START (or 'first': the first step with forecasts) to VAL_START, "
                        "validate to TEST_START, test from there to the end")
    p.add_argument("--scale", type=float, default=1.0, help="multiply all demand (OD and link loads) by this")
    p.add_argument("--forecasts", type=Path, nargs="+", default=None,
                   help="(T, k, E) link-load forecast files at scale 1 (ntf.rl.forecasts), joined along k")
    p.add_argument("--timesteps", type=int, default=100_000, help="PPO environment steps at most")
    p.add_argument("--envs", type=int, default=4, help="training envs, stepped in turn in this process")
    p.add_argument("--episode-len", type=int, default=EnvConfig.episode_len)
    p.add_argument("--lam", type=float, default=EnvConfig.lam, help="weight of lost demand")
    p.add_argument("--mu", type=float, default=EnvConfig.mu, help="weight of switched cables")
    p.add_argument("--nu", type=float, default=EnvConfig.nu, help="weight of cables woken by the connectivity repair")
    p.add_argument("--flap", type=float, default=EnvConfig.flap,
                   help="weight of a cable switched again within --flap-window steps (see EnvConfig.flap)")
    p.add_argument("--flap-window", type=int, default=EnvConfig.flap_window)
    p.add_argument("--extra-loss", action="store_true",
                   help="charge lam only for demand lost beyond all-on at the same step (see EnvConfig.extra_loss)")
    p.add_argument("--ent-coef", type=float, default=0.0, help="PPO entropy bonus (SB3 default 0)")
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--policy", default="mlp", choices=["mlp", "pyg"],
                   help="network PPO trains: SB3's MLP, or the PyTorch Geometric GATv2 network of ntf.rl.gnn")
    p.add_argument("--net-arch", type=int, nargs="+", default=None,
                   help="MLP policy: hidden layer sizes, the same for the actor and the critic (default: SB3's 64 64)")
    p.add_argument("--hidden", type=int, default=64, help="GNN state size")
    p.add_argument("--layers", type=int, default=3, help="GNN message-passing rounds")
    p.add_argument("--imitate", default="none", choices=["none", "hypnos"],
                   help="first clone Hypnos on the training span (behaviour cloning + DAgger), then fine-tune")
    p.add_argument("--dagger", type=int, default=1, help="DAgger rounds after the first cloning")
    p.add_argument("--bc-epochs", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=20_000, help="validate every this many environment steps")
    p.add_argument("--patience", type=int, default=0,
                   help="early stopping (SB3 StopTrainingOnNoModelImprovement): stop once this many + 1 validations "
                        "in a row, counted after --min-evals, bring no new best (0: never)")
    p.add_argument("--min-evals", type=int, default=5, help="validations before early stopping may stop training")
    p.add_argument("--max-hours", type=float, default=0,
                   help="stop training after this many hours of PPO (0: no limit), keeping time for the test")
    p.add_argument("--sleep-minutes", type=float, default=0,
                   help="simulator delay: a cable asked to sleep carries traffic this much longer (whole steps, down)")
    p.add_argument("--wake-minutes", type=float, default=0,
                   help="simulator delay: a cable asked to wake carries nothing this much longer (whole steps, up)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sim-threads", type=int, default=None,
                   help="threads of the simulator's C++ backend (default: every core; use 1 when several trainings "
                        "run side by side)")
    p.add_argument("--route-cache-mb", type=float, default=None,
                   help="memory for the simulator's saved routings (default its CACHE_BYTES, 1 GiB); sampled actions "
                        "make a new sleep set nearly every step, so on large networks the cache fills up")
    p.add_argument("--out", type=Path, required=True, help="run directory")
    p.add_argument("--test-only", action="store_true",
                   help="train nothing: test the models saved in --out again, write score.json and compare it with "
                        "test.json")
    return p


def test(out: Path, data: NetworkData, sim, observe, forecasts, env: LinkSleepEnv, start: int, end: int) -> dict:
    """
    Every controller's scores on [start, end]: all on, Hypnos, and the run's saved models (the BC clone, PPO's best
    validation checkpoint, or its last model when there is none).
    """
    controllers = {"all on": AllOn(), "Hypnos": Hypnos(sim, observe.names)}
    if (out / "bc_model.zip").exists():
        controllers["BC (Hypnos clone)"] = RLSleep.from_run(out, "bc_model", forecasts=forecasts, simulator=sim)
    best = "best_model" if (out / "best_model.zip").exists() else "last_model"
    if (out / f"{best}.zip").exists():
        controllers[f"PPO ({best})"] = RLSleep.from_run(out, best, forecasts=forecasts, simulator=sim)
    results = {}
    for name, controller in controllers.items():
        result = results[name] = rollout(controller, data, env, start, end)
        print(f"test, {name}: " + ", ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}"
                                            for k, v in result.items()))
    return results


def compare(saved: dict, now: dict) -> None:
    """Print how far the scores of a new test lie from those of test.json."""
    for name, scores in now.items():
        if name not in saved:
            print(f"{name}: not in test.json")
            continue
        gaps = {k: abs(v - saved[name][k]) for k, v in scores.items() if k in saved[name]}
        worst = max(gaps, key=gaps.get)
        print(f"{name}: {'identical' if not any(gaps.values()) else f'largest difference {worst} {gaps[worst]:.3g}'}")


def main(argv=None):
    a = parser().parse_args(argv)
    if a.sim_threads:
        fast.THREADS = a.sim_threads
    if a.route_cache_mb:
        simulator.CACHE_BYTES = int(a.route_cache_mb * 2 ** 20)

    # The traffic matrix in bit/s as a memory map (data.od is empty; see isp_data): loaded the usual way, SWITCH's
    # matrix alone would take 11-15 GB through the copies to the simulator.
    data, od_bps = isp_data(str(ROOT / "data" / "isp" / a.network))
    if a.scale != 1:  # loads are linear in the OD with every link up, so both scale alike (the simulator scales od_bps)
        data = NetworkData(data.loads * a.scale, data.imputed, data.links, data.calendar, data.od * a.scale)
    forecasts = load_forecasts(a.forecasts, a.scale)
    sim, observe = build(data, forecasts=forecasts, flap_window=a.flap_window if a.flap > 0 else 0, od_bps=od_bps,
                         scale=a.scale, sleep_minutes=a.sleep_minutes, wake_minutes=a.wake_minutes)
    T = len(observe)

    def step(date: str) -> int:
        return int(data.loads.index.searchsorted(pd.Timestamp(date, tz="UTC")))

    first = observe.first if a.dates[0] == "first" else step(a.dates[0])  # first training step
    if first < observe.first:
        raise ValueError(f"--dates starts training at step {first}, before the forecasts' first step "
                         f"(step {observe.first})")
    train_end, val_end = step(a.dates[1]), step(a.dates[2])
    cfg = EnvConfig(a.episode_len, a.lam, a.mu, a.nu, a.extra_loss, a.flap, a.flap_window)
    # Validation runs the whole validation span as one deterministic episode, so checkpoints are compared on the same
    # steps every time.
    val_cfg = EnvConfig(val_end - train_end - 1, a.lam, a.mu, a.nu, a.extra_loss, a.flap, a.flap_window)
    split = {"train": [first, train_end], "val": [train_end, val_end], "test": [val_end, T]}
    print(f"{a.network}: {T} steps, {len(sim.cables)} cables, {len(observe.names)} can sleep "
          f"({', '.join(observe.names)}); train [{first}, {train_end}), val [{train_end}, {val_end}), "
          f"test [{val_end}, {T}); observation {observe.dim} values; delays: sleep {sim.sleep_steps} steps, "
          f"wake {sim.wake_steps} steps"
          + ("" if forecasts is None else f", {observe.k} forecast rows from {', '.join(f.name for f in a.forecasts)}"))
    out = a.out
    test_env = LinkSleepEnv(sim, observe, (first, train_end), cfg)  # its span is unused: rollout sets the stretch

    if a.test_only:
        results = test(out, data, sim, observe, forecasts, test_env, val_end, T - 1)
        (out / "score.json").write_text(json.dumps({"split": split, "test": results}, indent=2))
        if (out / "test.json").exists():
            compare(json.loads((out / "test.json").read_text())["test"], results)
        return

    check_env(LinkSleepEnv(sim, observe, (first, train_end), cfg))
    train = DummyVecEnv([lambda: Monitor(LinkSleepEnv(sim, observe, (first, train_end), cfg))] * a.envs)
    val = DummyVecEnv([lambda: Monitor(LinkSleepEnv(sim, observe, (train_end, val_end), val_cfg))])

    out.mkdir(parents=True, exist_ok=True)
    (out / "names.json").write_text(json.dumps(observe.names))
    (out / "observation.json").write_text(json.dumps({"rerouted": True, "forecast_steps": observe.k,
                                                         "flap_window": observe.flap_window,
                                                         "sleep_steps": sim.sleep_steps, "wake_steps": sim.wake_steps}))
    config = {k: [str(f) for f in v] if k == "forecasts" and v else str(v) if isinstance(v, Path) else v
              for k, v in vars(a).items()}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    if a.net_arch is not None and a.policy != "mlp":
        raise ValueError("--net-arch sizes the MLP policy; the GNN takes --hidden and --layers")
    if a.policy == "pyg":
        policy, kwargs = PygGNNPolicy, {"topology": topology(sim, observe), "hidden": a.hidden, "layers": a.layers}
    else:
        policy, kwargs = "MlpPolicy", {} if a.net_arch is None else {"net_arch": dict(pi=a.net_arch, vf=a.net_arch)}
    model = PPO(policy, train, gamma=a.gamma, ent_coef=a.ent_coef, seed=a.seed, device="cpu", verbose=1,
                policy_kwargs=kwargs)
    print(f"policy {a.policy}: {sum(p.numel() for p in model.policy.parameters())} parameters")
    if a.imitate == "hypnos":
        start = time.time()
        expert = Hypnos(sim, observe.names)
        teach = LinkSleepEnv(sim, observe, (first, train_end), cfg)
        X, Y, _ = collect(teach, data, expert, first, train_end - 1)
        losses = clone(model.policy, X, Y, a.bc_epochs, seed=a.seed)
        for _ in range(a.dagger):
            Xd, Yd, _ = collect(teach, data, expert, first, train_end - 1, learner=model.policy)
            X, Y = np.concatenate([X, Xd]), np.concatenate([Y, Yd])
            losses = clone(model.policy, X, Y, a.bc_epochs, seed=a.seed)
        model.save(out / "bc_model")
        print(f"cloned Hypnos on {len(X)} states ({a.dagger} DAgger rounds) in {time.time() - start:.0f} s, "
              f"final BC loss {losses[-1]:.4f}; expert sleeps {Y.mean():.3f} of the controllable cables")
    stop = None
    if a.patience > 0:
        stop = StopTrainingOnNoModelImprovement(max_no_improvement_evals=a.patience, min_evals=a.min_evals, verbose=1)
    callback = EvalCallback(val, n_eval_episodes=1, eval_freq=max(1, a.eval_every // a.envs), deterministic=True,
                            best_model_save_path=str(out), log_path=str(out), verbose=1, callback_after_eval=stop)
    budget = StopAfter(a.max_hours) if a.max_hours > 0 else None
    start = time.time()
    if a.timesteps > 0:
        model.learn(a.timesteps, callback=[callback] + ([budget] if budget else []))
        model.save(out / "last_model")
    early = model.num_timesteps < a.timesteps
    trained = {"timesteps": int(model.num_timesteps), "seconds": round(time.time() - start), "stopped_early": bool(early),
               "stopped_by": "time" if budget and budget.fired else "patience" if early else None,
               "best_val_reward": float(callback.best_mean_reward)}
    print(f"trained {trained['timesteps']} steps in {trained['seconds']} s"
          + (" (stopped early)" if trained["stopped_early"] else "") + f" -> {out}")

    results = test(out, data, sim, observe, forecasts, test_env, val_end, T - 1)
    (out / "test.json").write_text(json.dumps({"training": trained, "split": split, "test": results}, indent=2))


if __name__ == "__main__":
    main()
