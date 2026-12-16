import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from gymnasium.spaces import Box, MultiBinary
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from ntf.data.dataset import NetworkData
from ntf.data.graph import Graph
from ntf.data.traffic_matrix import node_order, od_columns
from ntf.simulator import fast
from ntf.simulator.simulator import Simulator, make_simulator


@dataclass
class EnvConfig:
    episode_len: int = 288
    """
    Steps per training episode (1 day at 5 min)
    """
    lam: float = 10.0
    """
    Weight of the share of demand lost
    """
    mu: float = 0.1
    """
    Weight of the share of cables switched (asleep <-> awake) this step
    """
    nu: float = 0.1
    """
    Weight of the share of cables asked to sleep that had to be woken to keep the network connected
    """
    extra_loss: bool = False
    """
    Charge lam only for the demand lost beyond what is lost with every cable awake at the same step (the loss the
    sleep set causes), instead of for all demand lost. The all-on loss does not depend on the action, so this keeps
    the best policy and removes noise: in congested steps on Abilene all-on itself loses about 5x more than sleeping
    adds, which otherwise dominates the reward
    """
    flap: float = 0.0
    """
    Weight of a cable switched again less than flap_window steps after its previous switch. Every switch makes the
    routing protocol (IGP, and BGP next hops) reconverge, which takes a while to settle, so switching a cable back and
    forth is costly: it should only pay when it avoids losing demand. In the same unit as sleep: flap = 12 charges a
    flap as much as one cable saves by sleeping for 12 steps
    """
    flap_window: int = 12
    """
    Steps (12 = 1 h at 5 min) within which a second switch of the same cable counts as a flap
    """


def router_graph(data: NetworkData) -> Graph:
    """
    The router graph of `data`, as to_link_matrix gives it, without building the (T, N, N) loads.
    """
    nodes = node_order(data.links)
    index = {name: k for k, name in enumerate(nodes)}
    i, j = data.links.src.map(index).to_numpy(), data.links.dst.map(index).to_numpy()
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    adjacency[i, j] = True
    return Graph(nodes, adjacency | adjacency.T, True)


def isp_data(prefix: str) -> tuple[NetworkData, np.ndarray]:
    """
    A network written by main.py (prefix e.g. 'data/isp/switch') without loading its traffic matrix: the NetworkData
    with an empty `od` (same index), and the (T, N, N) matrix in bit/s (routers in node_order, as router_graph) as a
    read-only memory map of `{prefix}_od_bps.npy`, written from `{prefix}_od.parquet` on first use (missing values
    as 0 and negatives as 0, as make_simulator does). Pass it to build(..., od_bps=...).

    Mapped from disk, the matrix (3.7 GB for SWITCH, 10 GB for SURF) is never copied into a process: the operating
    system keeps it in its file cache, shared by every run reading it, and can drop it under memory pressure instead
    of swapping. Through NetworkData.od and make_simulator it would be copied four times.
    """
    loads = pd.read_parquet(f"{prefix}_loads.parquet")
    links = pd.read_csv(f"{prefix}_links.csv")
    data = NetworkData(loads, pd.read_parquet(f"{prefix}_imputed.parquet"), links,
                       pd.read_parquet(f"{prefix}_calendar.parquet"), pd.DataFrame(index=loads.index))
    path = Path(f"{prefix}_od_bps.npy")
    if not path.exists():
        nodes = node_order(links)
        columns = od_columns(nodes)
        source = pq.ParquetFile(f"{prefix}_od.parquet")
        part = path.with_name(path.stem + ".part.npy")
        out = np.lib.format.open_memmap(part, mode="w+", dtype=np.float64, shape=(len(loads), len(nodes), len(nodes)))
        flat = out.reshape(len(loads), -1)
        for s in range(0, len(columns), 1000):  # 1000 pairs at a time: 0.2 GB for SWITCH
            block = np.column_stack([c.to_numpy() for c in source.read(columns=columns[s:s + 1000]).columns])
            flat[:, s:s + 1000] = np.clip(np.nan_to_num(block), 0, None) * 1e9  # Gbit/s -> bit/s
        out.flush()
        del out, flat
        part.rename(path)
    return data, np.load(path, mmap_mode="r")


def simulator_from(data: NetworkData, graph: Graph, od_bps: np.ndarray, scale: float = 1.0,
                   sleep_minutes: float = 0, wake_minutes: float = 0) -> Simulator:
    """
    make_simulator for a traffic matrix that is already a (T, N, N) array in bit/s (e.g. isp_data's memory map), used
    as it is: Simulator copies whatever it is given (np.array in its checks), so it is built on the first step and
    then handed the whole matrix as `od`, the attribute it reads demand from. isp_data has checked the values.
    sleep_minutes, wake_minutes: the simulator's delays (see Simulator and LinkStates).
    """
    n = len(graph.nodes)
    if od_bps.shape != (len(data.loads), n, n):
        raise ValueError(f"od_bps must be (T={len(data.loads)}, {n}, {n}), got {od_bps.shape}")
    idx = {name: i for i, name in enumerate(graph.nodes)}
    sim = Simulator(od_bps=od_bps[:1], links=np.c_[data.links.src.map(idx), data.links.dst.map(idx)],
                    names=graph.nodes, capacity_bps=data.links.capacity_gbps.to_numpy() * 1e9,
                    weights=data.links.weight.to_numpy(), scale=scale, sleep_minutes=sleep_minutes,
                    wake_minutes=wake_minutes)
    sim.od = od_bps
    return sim


class LinkStates:
    """
    Which one-way links of `sim` carry traffic, under its sleep and wake delays (Simulator: asked to sleep, a link
    carries traffic for sleep_minutes more; asked to wake, it carries nothing for wake_minutes more). Holds
    Simulator.step's state (on, switch_at, and the step t it simulates next) and advances it with Simulator.step
    itself, run on this object, whose loads() computes nothing: every env keeps its own state while all envs share one
    simulator, which is then only asked for loads (Simulator.loads of the links that are on). With no delays the
    links are exactly the ones asked for.
    """

    def __init__(self, sim: Simulator, t: int):
        self.sim, self.t = sim, t
        # what Simulator.step reads besides on and switch_at
        self.od, self.links, self.reverse = sim.od, sim.links, sim.reverse
        self.sleep_steps, self.wake_steps = sim.sleep_steps, sim.wake_steps
        self.on, self.switch_at = np.ones(len(sim.links), dtype=bool), np.full(len(sim.links), -1)
        # per one-way link, steps from the last simulated step until it switches (0: no change under way)
        self.switch_in = np.zeros(len(sim.links), dtype=int)

    def _off(self, sleeping, one_way):
        return self.sim._off(sleeping, one_way)

    def loads(self, sleeping, t, one_way=False) -> dict:
        return {}

    def advance(self, cables: set[int]) -> None:
        """
        Ask for the simulator cables `cables` asleep at step t, apply what lands at t, and move to t + 1.
        """
        self.switch_in = Simulator.step(self, cables)["switch_in"]

    def down(self) -> frozenset:
        """
        The one-way links carrying no traffic (asleep, or still waking up).
        """
        return frozenset(np.flatnonzero(~self.on).tolist())

    def asleep(self, cables: list[tuple[int, ...]]) -> np.ndarray:
        """
        Per cable (as tuples of link ids), whether none of its links carries traffic: a cable still going to sleep
        is awake, one waking up is asleep until it carries traffic again.
        """
        return np.array([not self.on[list(c)].any() for c in cables], dtype=bool)


def cable_names(sim: Simulator) -> list[str]:
    """
    One name per simulator cable, 'A-B' after its first direction; parallel cables get '#2', '#3', ...
    """
    names, seen = [], {}
    for cable in sim.cables:
        a, b = sim.links[cable[0]]
        base = f"{sim.names[a]}-{sim.names[b]}"
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base}#{seen[base]}")
    return names


def components(sim: Simulator, off) -> int:
    """
    Number of groups of routers that reach each other both ways, with the cables `off` (simulator ids) asleep.
    """
    on = np.ones(len(sim.links), dtype=bool)
    for c in off:
        on[list(sim.cables[c])] = False
    a, b = sim.links[on].T
    graph = csr_array((np.ones(len(a)), (a, b)), shape=(sim.n, sim.n))
    return connected_components(graph, directed=True, connection='strong')[0]


def sleepable_cables(sim: Simulator) -> list[int]:
    """
    Cables the network can lose on their own without splitting; the others (bridges) always stay awake.
    """
    whole = components(sim, ())
    return [c for c in range(len(sim.cables)) if components(sim, (c,)) == whole]


def routed_loads(sim: Simulator, off: frozenset, od: np.ndarray) -> np.ndarray:
    """
    (steps, links): load of every link if each passed everything, for `od` (steps x n * n, bit/s, already scaled)
    routed around the one-way links `off` (as Simulator._off gives them). Uses the simulator's cached routing of that
    sleep set (private: it has no public getter): next hops per destination with the C++ backend (fast.loads), the
    links x pairs matrix R with the numpy code.
    """
    route = sim._route(off)
    return fast.loads(route, od) if "order" in route else (route["R"] @ od.T).T


def encode(off: set[str], names: list[str]) -> np.ndarray:
    return np.array([n in off for n in names], dtype=np.int8)


def decode(action, names: list[str]) -> set[str]:
    return {names[i] for i in np.flatnonzero(action)}


class Observation:
    """
    What the agent sees at step t. This information is purely built from what the SleepModel.decide function receives.
    """

    def __init__(self, data: NetworkData, names: list[str], forecasts: np.ndarray | None = None,
                 simulator: Simulator | None = None, flap_window: int = 0, delays: Simulator | None = None):
        """
        forecasts: (T, k, E) link-load forecasts in Gbit/s, row t for after step t (ntf.rl.forecasts), or None.
        simulator: include the rerouted utilisation (routed with this simulator). flap_window: include how recently
        each cable switched. delays: the simulator, when it has sleep or wake delays: the agent then also sees, per
        controllable cable,
        whether it carries no traffic and the steps until its switch under way lands (over the longer delay), from
        the LinkStates passed to __call__.
        """
        self.names = list(names)
        self.sim = simulator
        self.flap_window = flap_window
        if simulator is not None:
            if len(simulator.links) != len(data.links):
                raise ValueError('simulator and data have different links')
            every = {name: c for c, name in enumerate(cable_names(simulator))}
            self.ids = {name: every[name] for name in self.names}
        self.delay_steps = 0 if delays is None else max(delays.sleep_steps, delays.wake_steps)
        if self.delay_steps:
            every = {name: c for c, name in enumerate(cable_names(delays))}
            self.cables = [delays.cables[every[name]] for name in self.names]
        # (T, E), links order
        self.util = np.nan_to_num(data.utilisation[data.links.link].to_numpy(np.float32))
        angle = 2 * np.pi * data.calendar.hour.to_numpy() / 24
        self.clock = np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)
        forecast = forecasts
        if forecast is None:
            self.forecast, self.first = None, 0
        else:
            if forecast.shape[0] != len(self.util) or forecast.shape[2] != self.util.shape[1]:
                raise ValueError(f'forecasts must be (T={len(self.util)}, k, E={self.util.shape[1]}), '
                                 f'got {forecast.shape}')
            ready = np.isfinite(forecast).all(axis=(1, 2))
            # first step with a full context
            self.first = int(np.argmax(ready))
            if not ready[self.first:].all():
                raise ValueError(f'forecasts are missing after step {self.first}')
            self.forecast = np.nan_to_num(forecast / data.links.capacity_gbps.to_numpy()).astype(np.float32)
        self.k = 0 if self.forecast is None else self.forecast.shape[1]
        self.dim = ((self.k + 1 + (simulator is not None)) * self.util.shape[1]
                    + len(self.names) * (1 + (flap_window > 0) + 2 * (self.delay_steps > 0)) + 2)

    def __len__(self):
        return len(self.util)

    def rerouted(self, t: int, off: set[str], links: 'LinkStates | None' = None) -> np.ndarray:
        """
        Utilisation of every link at t with the demand of t routed around the cables `off`, before any loss; with
        `links`, around the links that carry no traffic (the same without delays).
        """
        sim = self.sim
        od = sim.od[t].reshape(1, -1) * sim.scale
        down = links.down() if links is not None else sim._off({self.ids[n] for n in off}, False)
        return routed_loads(sim, down, od)[0] / sim.capacity

    def recency(self, t: int, last: dict[str, int] | None) -> np.ndarray:
        """
        Per controllable cable, 1 - (t - last[name]) / flap_window clipped to [0, 1]; 0 for cables not in `last`.
        """
        last = last or {}
        ago = np.array([t - last.get(n, t - self.flap_window) for n in self.names], dtype=np.float32)
        return np.clip(1 - ago / self.flap_window, 0, 1)

    def __call__(self, t: int, off: set[str], last: dict[str, int] | None = None,
                 links: 'LinkStates | None' = None) -> np.ndarray:
        """
        off: the cables asked to sleep. last: step at which each cable's request last changed (the first step it
        applied to); only read with flap_window > 0. links: the links' state at t (LinkStates), needed with delays.
        """
        parts = [self.util[t]]
        if self.sim is not None:
            parts.append(self.rerouted(t, off, links))
        parts.append(encode(off, self.names))
        if self.flap_window > 0:
            parts.append(self.recency(t, last))
        if self.delay_steps:
            if links is None:
                raise ValueError('an observation with delays needs the links\' state')
            parts.append(links.asleep(self.cables).astype(np.float32))
            parts.append(np.array([links.switch_in[list(c)].max() for c in self.cables], dtype=np.float32)
                         / self.delay_steps)
        parts.append(self.clock[t])
        if self.forecast is not None:
            parts.insert(0, self.forecast[t].ravel())
        return np.concatenate(parts, dtype=np.float32)


def build(data: NetworkData, forecasts: np.ndarray | None = None, rerouted: bool = True,
          flap_window: int = 0, od_bps: np.ndarray | None = None,
          scale: float = 1.0, sleep_minutes: float = 0, wake_minutes: float = 0) -> tuple[Simulator, Observation]:
    """
    The simulator for `data` and the observation over its controllable cables. Both are read-only during an
    episode, so every env on the same data can share them. forecasts: precomputed link-load forecasts (see
    Observation), or None. rerouted: include the rerouted utilisation.
    flap_window: include how recently each cable switched (pass EnvConfig.flap_window when cfg.flap > 0).
    od_bps: simulate this (T, N, N) matrix in bit/s instead of data.od, without copying it (see isp_data), with
    demand multiplied by `scale` in the simulator (data.loads must already be scaled alike).
    sleep_minutes, wake_minutes: the simulator's delays; with either above 0 the observation includes each cable's
    actual state (see Observation).
    """
    graph = router_graph(data)
    if od_bps is None:
        sim = make_simulator(data, graph)
        if sleep_minutes or wake_minutes:
            # make_simulator takes no delays: set them as Simulator.__init__ does (rounded to whole 5-minute steps)
            sim.sleep_steps, sim.wake_steps = math.floor(sleep_minutes / 5), math.ceil(wake_minutes / 5)
    else:
        sim = simulator_from(data, graph, od_bps, scale, sleep_minutes, wake_minutes)
    every = cable_names(sim)
    names = [every[c] for c in sleepable_cables(sim)]
    delayed = sim if max(sim.sleep_steps, sim.wake_steps) > 0 else None
    return sim, Observation(data, names, forecasts, sim if rerouted else None, flap_window, delayed)


class LinkSleepEnv(gym.Env):
    """
    Gymnasium environment for the link-sleep controller, on top of the ntf.simulator.
    The env's t is the only clock: the simulator is asked with Simulator.loads(sleeping, t), which never moves its own.

    The action is the set of cables asked to sleep at t + 1 (after the connectivity repair: `off`). Under the
    simulator's delays (Simulator.sleep_steps, wake_steps) the env's LinkStates `links` say which links actually carry
    traffic: the loads, the demand lost and the cables counted asleep (in the reward and in info['asleep']) are those
    of the links' actual state, a cable counting as asleep when none of its links carries traffic (so while it wakes
    up, but not while it goes to sleep); switches, flaps and the repair are counted on the requests. Without delays
    the two are the same.

    Training episodes start at a random step of `span` = [first, last + 1) and run cfg.episode_len steps. Pass
    options={'t': start, 'end': end} to reset() to run a fixed stretch instead (as ntf.evaluation.rollout does).

    When selecting possible actions, cables whose removal alone splits the network (bridges) 
    can never sleep and are left out. 
    """

    metadata = {'render_modes': []}

    def __init__(self, simulator: Simulator, observation: Observation, span: tuple[int, int],
                 cfg: EnvConfig | None = None):
        super().__init__()
        self.sim, self.observe, self.cfg = simulator, observation, cfg or EnvConfig()
        self.names = observation.names
        ids = {name: c for c, name in enumerate(cable_names(simulator))}
        self.ids = {name: ids[name] for name in self.names}
        self.cables = [simulator.cables[self.ids[n]] for n in self.names]  # link ids of each controllable cable
        self.whole = components(simulator, ())
        # frozenset of sleeping names -> components(), filled as sleep sets come up
        self._groups = {}
        # (step, scale) -> percent of demand lost with every cable awake
        self._all_on = {}
        # Per step, the busier direction of each controllable cable with every cable awake: repair wakes busy ones first.
        self.busy = np.stack([observation.util[:, list(simulator.cables[self.ids[n]])].max(axis=1)
                              for n in self.names], axis=1)
        lo, hi = span
        if not observation.first <= lo < hi <= len(observation):
            raise ValueError(f'span {span} must lie within [{observation.first}, {len(observation)}]')
        if hi - lo <= self.cfg.episode_len:
            raise ValueError(f'span {span} is too short for episodes of {self.cfg.episode_len} steps')
        self.span = (lo, hi)
        self.action_space = MultiBinary(len(self.names))
        self.observation_space = Box(-np.inf, np.inf, (observation.dim,), np.float32)
        self.t = self.end = lo
        # cables asked to sleep at t
        self.off: set[str] = set()
        # cable -> first step its current request applied to, if the request changed this episode
        self.last: dict[str, int] = {}
        # the links' actual state; every episode starts with all of them up and no change under way
        self.links = LinkStates(simulator, lo + 1)
        if observation.flap_window and observation.flap_window != self.cfg.flap_window:
            raise ValueError('observation.flap_window must match cfg.flap_window')

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and 't' in options:
            self.t, self.end = int(options['t']), int(options['end'])
            if not self.observe.first <= self.t < self.end < len(self.observe):
                raise ValueError(f'Need {self.observe.first} <= t < end < {len(self.observe)}, got {options}')
        else:
            lo, hi = self.span
            n = self.cfg.episode_len
            self.t = int(self.np_random.integers(lo, hi - n))
            self.end = self.t + n
        self.off, self.last = set(), {}
        self.links = LinkStates(self.sim, self.t + 1)
        return self.observe(self.t, self.off, self.last, self.links), {}

    def step(self, action):
        asked = decode(action, self.names)
        off = self.repair(asked, self.t)
        self.links.advance({self.ids[n] for n in off})  # the links' state at t + 1
        result = self.sim.loads(self.links.down(), self.t + 1, one_way=True)
        asleep = int(self.links.asleep(self.cables).sum())
        lost_pct = float(result['lost_pct'])
        demand = float(self.sim.od[self.t + 1].sum() * self.sim.scale)
        woken = len(asked) - len(off)
        charged = lost_pct - self.all_on_lost_pct(self.t + 1) if self.cfg.extra_loss else lost_pct
        switched = off ^ self.off
        flapped = sum(self.t + 1 - self.last[n] < self.cfg.flap_window for n in switched if n in self.last)
        reward = self.reward(charged, off, self.off, woken, flapped, asleep)
        info = {'asleep': asleep, 'requested': len(off), 'woken': woken, 'switched': len(switched),
                'flapped': flapped, 'lost_pc': lost_pct, 'demand_bps': demand, 'lost_bps': demand * lost_pct / 100,
                'max_util': float(result['utilisation'].max())}
        self.t, self.off = self.t + 1, off
        self.last.update({n: self.t for n in switched})
        return self.observe(self.t, self.off, self.last, self.links), reward, False, self.t >= self.end, info

    def all_on_lost_pct(self, t: int) -> float:
        """
        Percent of the demand of step t lost with every cable awake (cached per step and scale).
        """
        key = (t, self.sim.scale)
        if key not in self._all_on:
            self._all_on[key] = float(self.sim.loads(set(), t)['lost_pct'])
        return self._all_on[key]

    def reward(self, lost_pct: float, off: set[str], prev_off: set[str], woken: int, flapped: int = 0,
               asleep: int | None = None) -> float:
        """
        Share of all cables asleep (`asleep` cables, by default the cables asked to sleep, `off`), minus lam * share
        of demand lost (cfg.extra_loss: only beyond all-on), mu * share switched, nu * share woken, flap * share
        switched again within cfg.flap_window steps (switches counted on the requests, off against prev_off).
        """
        n = len(self.sim.cables)
        cfg = self.cfg
        asleep = len(off) if asleep is None else asleep
        return ((asleep - cfg.mu * len(off ^ prev_off) - cfg.nu * woken - cfg.flap * flapped) / n
                - cfg.lam * lost_pct / 100)

    def repair(self, off: set[str], t: int) -> set[str]:
        """
        Wake cables until the network is as connected as with every cable awake. Each round considers the cables
        whose waking rejoins something and wakes, in this order of preference: one that is awake now (newly asked to
        sleep) rather than one already asleep, so the repair keeps the current sleep set and does not itself switch
        cables back and forth; the one that rejoins the most; the busiest (all-on utilisation at t); the first by
        name.
        """
        off = frozenset(off)
        busy = dict(zip(self.names, self.busy[t]))
        while (now := self._components(off)) > self.whole:
            helps = [n for n in sorted(off) if self._components(off - {n}) < now]
            off -= {min(helps, key=lambda n: (n in self.off, self._components(off - {n}), -busy[n]))}
        return set(off)

    def _components(self, off: frozenset) -> int:
        if off not in self._groups:
            # Bounded: when sampled actions split the network, the repair tries about one set per sleeping cable
            # each round (SWITCH: ~170 sets, 0.7 MB, per step), so an unbounded cache grows without end.
            if len(self._groups) >= 5_000:  # ~20 MB per env
                self._groups.clear()
            self._groups[off] = components(self.sim, {self.ids[n] for n in off})
        return self._groups[off]
