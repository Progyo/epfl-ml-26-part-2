"""
Sleep controllers running the simulator one step at a time, every step kept, for the map (ntf.simulator.view).

A Run plays one controller through LinkSleepEnv as ntf.evaluation.rollout does (the same simulator, delays and
connectivity repair; every link on at its first step) and keeps each step it played, so the map can go back and forth
over them. A run only goes forward, and only as far as it is asked. A Replay holds one run per controller, all from
the same start step, so that they can be compared side by side at any step.

    replay = Replay(data, sim, {"Hypnos": lambda sim, data: Hypnos(sim)})
    run = replay.runs_at(500, ["Hypnos"])["Hypnos"]
    run.frames[500]["down"]   # the one-way links carrying no traffic at step 500 under Hypnos
"""
import ast
import json
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

from ntf.data.dataset import NetworkData
from ntf.model.base import SleepModel
from ntf.rl.environment import EnvConfig, LinkSleepEnv, Observation, cable_names, encode, sleepable_cables
from ntf.rl.forecasts import load_forecasts, resolve
from ntf.simulator.simulator import DATA, Simulator

Agent = Callable[[Simulator, NetworkData], SleepModel]
"""
A controller for the map: called with the simulator and the data the run sees (demand already multiplied by the
simulator's scale), it returns a fresh SleepModel. Called again every time the runs restart, so that no state carries
over from one run to the next.
"""

WARMUP = 12
"""
Steps a run plays before the step it is (re)started for: 1 h, longer than the delays and the flap window
"""
CATCH_UP = 288
"""
Most steps a run plays to reach the step asked for (1 day). Further ahead, every run restarts WARMUP steps before it
"""

# what the runs add up, per step: LinkSleepEnv.step's info keys
TOTALS = ("asleep", "switched", "flapped", "woken", "lost_bps", "demand_bps")
# forecasts read by from_spec, shared by the runs trained on the same files
_FORECASTS: dict[tuple[Path, ...], np.ndarray] = {}


class Run:
    """
    One controller played from step `start` on (every link on at `start`). frames[t] is step t:
    asked: the cables the controller put to sleep for t (decided at t - 1); off: the request that ran (asked, or with
    the cables switched by hand in place of the controller's choice for them), after the connectivity repair;
    forced: the cables switched by hand at t; down: the one-way links carrying no traffic at t (`off` unless delays
    hold a change back); switch_in: one-way link -> steps from t until its change under way lands; info:
    LinkSleepEnv.step's for t; totals: TOTALS added up over steps start + 1 .. t.

    overrides: step -> the request that runs at that step instead of the controller's, and the cables switched by hand
    in it (see switch). The controller is still asked at every step, so that its own state moves on as it would.
    """

    def __init__(self, env: LinkSleepEnv, data: NetworkData, model: SleepModel, start: int,
                 overrides: dict[int, dict] | None = None):
        env.reset(options={"t": start, "end": len(env.observe) - 1})
        self.env, self.data, self.model, self.start = env, data, model, start
        self.overrides = dict(overrides or {})
        self.frames = {start: {"asked": set(), "off": set(), "forced": set(), "down": frozenset(), "switch_in": {},
                               "info": None, "totals": dict.fromkeys(TOTALS, 0)}}
        # the env's state before the last step played, to play that step again with a cable switched by hand
        self._before = None

    @property
    def last(self) -> int:
        """
        The last step played.
        """
        return self.env.t

    def play_to(self, t: int) -> dict:
        """
        Step t's frame, playing the steps up to it first (start <= t < the data's last step).
        """
        env = self.env
        while env.t < t:
            asked = set(self.model.decide(self.data, env.t, set(env.off))) & set(env.names)
            override = self.overrides.get(env.t + 1)
            self._before = self._save()
            _, _, _, _, info = env.step(encode(override["off"] if override else asked, env.names))
            self._record(asked, override["cables"] if override else set(), info)
        return self.frames[t]

    def switch(self, cable: str) -> None:
        """
        Switch `cable` by hand at the last step played, in place of the controller's request for it: a cable asked to
        sleep is asked to stay on, and the other way round. The step is played again with that request, through the
        same delays and connectivity repair as any request, and the controller decides the next step from there.
        Refused (ValueError) at the start, and when the repair would keep the cable on.
        """
        env, t = self.env, self.last
        if t == self.start:
            raise ValueError(f"step {t} is where this run starts, with every link on: switch links from step "
                             f"{t + 1} on")
        frame = self.frames[t]
        want = frame["off"] ^ {cable}
        after = self._save()
        self._load(self._before)
        if cable in want and cable not in env.repair(want, env.t):
            self._load(after)
            raise ValueError(f"{cable} cannot sleep at step {t}: with the cables already asleep the network would "
                             f"split")
        _, _, _, _, info = env.step(encode(want, env.names))
        cables = frame["forced"] ^ {cable}
        if cables:
            self.overrides[t] = {"off": want, "cables": cables}
        else:  # switched back as the controller had it
            self.overrides.pop(t, None)
        self._record(frame["asked"], cables, info)

    def _record(self, asked: set, forced: set, info: dict) -> None:
        env = self.env
        switch_in = env.links.switch_in
        before = self.frames[env.t - 1]["totals"]
        self.frames[env.t] = {"asked": asked, "off": set(env.off), "forced": set(forced), "down": env.links.down(),
                              "switch_in": {int(k): int(switch_in[k]) for k in np.flatnonzero(switch_in)},
                              "info": info, "totals": {k: before[k] + info[k] for k in TOTALS}}

    def _save(self) -> tuple:
        """
        The env's state between two steps (its requests, their history and the links' state).
        """
        env, links = self.env, self.env.links
        return (env.t, set(env.off), dict(env.last), links.t, links.on.copy(), links.switch_at.copy(),
                links.switch_in.copy())

    def _load(self, saved: tuple) -> None:
        env, links = self.env, self.env.links
        env.t, off, last, links.t, on, switch_at, switch_in = saved
        env.off, env.last = set(off), dict(last)
        links.on, links.switch_at, links.switch_in = on.copy(), switch_at.copy(), switch_in.copy()

    def summary(self, t: int) -> dict:
        """
        Steps start + 1 .. t (t played): their number, cables asleep on average, percent of the demand lost,
        switches, flaps (switched again within the flap window), cables woken by the connectivity repair and cables
        switched by hand.
        """
        total, steps = self.frames[t]["totals"], t - self.start
        return {"steps": steps, "asleep": total["asleep"] / steps if steps else 0.0,
                "lost_pct": 100 * total["lost_bps"] / total["demand_bps"] if total["demand_bps"] else 0.0,
                "switches": total["switched"], "flaps": total["flapped"], "woken": total["woken"],
                "by_hand": sum(len(o["cables"]) for s, o in self.overrides.items() if s <= t)}


class Replay:
    """
    The runs of `agents` (name -> Agent) on `data`, simulated by `sim`, all from one start step.

    data: the NetworkData whose demand sim replays (sim.od, as ntf.rl.environment.build makes it), at scale 1; the
    controllers see its loads and demand multiplied by sim.scale, as the simulator does. The cables that can sleep
    and the repair are LinkSleepEnv's. first: no run starts before this step (the first at which every controller
    has its forecasts); runs_at gives none before it. failed: controller -> why it cannot run here (e.g. a policy
    trained with other delays than sim's), found when it was first played; it is not tried again.
    """

    def __init__(self, data: NetworkData, sim: Simulator, agents: dict[str, Agent], start: int = 0, first: int = 0):
        scale = sim.scale
        self.data = data if scale == 1 else NetworkData(data.loads * scale, data.imputed, data.links, data.calendar,
                                                        data.od * scale)
        self.sim, self.agents = sim, dict(agents)
        every = cable_names(sim)
        names = [every[c] for c in sleepable_cables(sim)]
        self.observe = Observation(self.data, names, delays=sim if max(sim.sleep_steps, sim.wake_steps) > 0 else None)
        # one env per controller, kept across restarts (reset by Run)
        self._envs: dict[str, LinkSleepEnv] = {}
        self.runs: dict[str, Run] = {}
        self.failed: dict[str, str] = {}
        self.first = max(self.observe.first, first)
        self.start = max(self.first, start)

    def runs_at(self, t: int, names: list[str]) -> dict[str, Run]:
        """
        The runs of the controllers `names`, each played up to step t (none before self.first, nor for a controller
        that failed). All runs restart WARMUP steps before t when t lies before their start, or more than CATCH_UP
        steps past where one of them (or a new one) would start playing.
        """
        if t < self.first:
            return {}
        behind = [t - (self.runs[n].last if n in self.runs else self.start) for n in names]
        if t < self.start or max(behind, default=0) > CATCH_UP:
            self.start, self.runs = max(self.first, t - WARMUP), {}
        for n in names:
            if n in self.failed:
                continue
            try:
                if n not in self.runs:
                    if n not in self._envs:
                        self._envs[n] = LinkSleepEnv(self.sim, self.observe, (self.observe.first, len(self.observe)),
                                                     EnvConfig(episode_len=1))
                    self.runs[n] = Run(self._envs[n], self.data, self.agents[n](self.sim, self.data), self.start)
                self.runs[n].play_to(t)
            except Exception as e:  # the controller cannot run here; the others go on
                traceback.print_exc()
                self.failed[n] = str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"
                self.runs.pop(n, None)
        return {n: self.runs[n] for n in names if n in self.runs}


    def switch(self, t: int, name: str, cable: str) -> None:
        """
        Switch `cable` by hand at step t in the run of controller `name` (see Run.switch). The run's steps after t are
        dropped; when t lies before its last step, the run is first played again from its start up to t, with the
        cables switched by hand before t (the controller decides as before, so the same steps come out).
        """
        if cable not in self.observe.names:
            raise ValueError(f"{cable} can never sleep: without it the network would split")
        run = self.runs_at(t, [name]).get(name)
        if name in self.failed:
            raise ValueError(f"{name} cannot run here: {self.failed[name]}")
        if run is None:
            raise ValueError(f"the controllers start at step {self.first}")
        if t < run.last:
            run = self.runs[name] = Run(self._envs[name], self.data, self.agents[name](self.sim, self.data),
                                        run.start, {s: o for s, o in run.overrides.items() if s <= t})
            run.play_to(t)
        run.switch(cable)


def load(network: str) -> tuple[NetworkData, np.ndarray | None]:
    """
    The data of the map: Abilene from the tszoo h5; SWITCH and SURF as ntf.rl.train loads them (written by
    ntf.data.isp), with their traffic matrix in bit/s as a memory map (data.od is then empty).
    """
    if network == "abilene":
        from ntf.data.abilene import load_abilene
        return load_abilene(), None
    from ntf.rl.environment import isp_data
    return isp_data(str(DATA / "isp" / network))


def from_spec(spec: str, network: str) -> tuple[str, Agent, dict | None]:
    """
    A controller named on the command line: 'hypnos', 'all-on', or a run directory written by ntf.rl.train (its
    best_model; a .zip file in it picks that model instead). Returns its name, its Agent and, for a run, how it was
    trained: scale, sleep_minutes and wake_minutes (from config.json), sleep_steps and wake_steps (from
    observation.json), names (its cables), run (its directory) and config. A run trained with forecasts gets the same
    forecast files, multiplied by the scale shown, as ntf.rl.train does; then `first` is the first step with forecasts
    (else 0). A policy trained with delays runs only under those (its observation depends on them); one trained
    without them runs under any, unaware of them.
    """
    if spec.lower() == "hypnos":
        from ntf.model.hypnos import Hypnos
        return "Hypnos", lambda sim, data: Hypnos(sim), None
    if spec.lower() in ("all-on", "allon", "all_on"):
        from ntf.model.all_on import AllOn
        return "All on", lambda sim, data: AllOn(), None
    path = Path(spec)
    run, model = (path.parent, path.stem) if path.suffix == ".zip" else (path, "best_model")
    if not (run / f"{model}.zip").is_file() or not (run / "names.json").is_file():
        raise ValueError(f"{spec!r} is neither hypnos, all-on, nor a run directory of ntf.rl.train "
                         f"(with {model}.zip and names.json)")
    config = json.loads((run / "config.json").read_text()) if (run / "config.json").is_file() else {}
    if config.get("network", network) != network:
        raise ValueError(f"{run} was trained on {config['network']}, not {network}")
    seen = json.loads((run / "observation.json").read_text()) if (run / "observation.json").is_file() else {}
    files = tuple(resolve(config.get("forecasts")))
    if files:
        missing = [str(f) for f in files if not f.is_file()]
        if missing:
            raise ValueError(f"{run} was trained with the forecasts {missing}, which are not on this computer")
        if files not in _FORECASTS:
            _FORECASTS[files] = load_forecasts(list(files), 1.0)
        forecasts = _FORECASTS[files]
        first = int(np.argmax(np.isfinite(forecasts).all(axis=(1, 2))))
    else:
        forecasts, first = None, 0

    steps = (int(seen.get("sleep_steps", 0)), int(seen.get("wake_steps", 0)))

    def agent(sim: Simulator, data: NetworkData) -> SleepModel:
        from ntf.model.rl_sleep import RLSleep
        if max(steps) and (sim.sleep_steps, sim.wake_steps) != steps:
            raise ValueError(f"trained with delays of {5 * steps[0]} min to sleep and {5 * steps[1]} min to wake: "
                             f"set those to run it")
        return RLSleep.from_run(run, model, simulator=sim,
                                forecasts=None if forecasts is None else forecasts * np.float32(sim.scale))

    name = run.name + ("" if model == "best_model" else f" ({model})")
    return name, agent, {"scale": float(config.get("scale", 1)),
                         "sleep_minutes": float(config.get("sleep_minutes", 0)),
                         "wake_minutes": float(config.get("wake_minutes", 0)),
                         "sleep_steps": int(seen.get("sleep_steps", 0)), "wake_steps": int(seen.get("wake_steps", 0)),
                         "names": json.loads((run / "names.json").read_text()), "first": first, "run": run,
                         "config": config}


def split(trained: dict, index) -> dict[str, tuple[int, int]]:
    """
    The steps of the whole data (`index`: its times) that a run of ntf.rl.train (`trained`, from from_spec) was
    trained, validated and tested on, as [first, end) per 'train', 'val' and 'test': from its test.json when it has
    one, else worked out from its config.json as ntf.rl.train does (--dates; runs from before it was the only way
    could also take --span, --train-end and --val-end, saved as text).
    """
    import pandas as pd

    def value(key: str, default=None):
        v = config.get(key, default)
        return ast.literal_eval(v) if isinstance(v, str) and v.startswith(("[", "(")) else None if v == "None" else v

    config = trained["config"]
    start, stop = value("span") or (0, len(index))
    test = trained["run"] / "test.json"
    if test.is_file() and "split" in (saved := json.loads(test.read_text())):
        return {k: (start + a, start + b) for k, (a, b) in saved["split"].items()}
    first = max(trained["first"] - start, 0)
    if value("dates"):
        dates, times = value("dates"), index[start:stop]

        def step(date: str) -> int:
            return int(times.searchsorted(pd.Timestamp(date, tz="UTC")))

        first = first if dates[0] == "first" else step(dates[0])
        train_end, val_end = step(dates[1]), step(dates[2])
    else:
        steps = stop - start
        train_end = int(float(config.get("train_end", 0.7)) * steps)
        val_end = int(float(config.get("val_end", 0.85)) * steps)
    return {"train": (start + first, start + train_end), "val": (start + train_end, start + val_end),
            "test": (start + val_end, stop)}
