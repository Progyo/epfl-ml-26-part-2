"""Hypnos (Röllin, Jacob, Vanbever, "A Sleep Study for ISP Networks", HotCarbon '24) as a sleep controller: the
baseline. No forecasting: at step t it decides from the link loads at t with every link up, and its choice holds for
step t + 1. It is stateless, like the original: every step is decided from scratch and `off` is ignored.

Port of the per-timestep loop of third_party/hypnos/Switch/eval_switch.py (identical in Surfnet/eval_surf.py), source
https://github.com/nsg-ethz/hypnos at commit 087acb3 (see third_party/hypnos/NOTICE). lib.get_network_util,
get_reroute_budget, check_bundles, get_links_to_sleep, optimize_link_sleep, check_connectedness and bundle_to_links
are rewritten over the simulator's link arrays instead of networkx graphs. Defaults are the published ones: bundles
on, two-connectedness off, link margin 0.2, budget scale 1, budget constants x = 250 and y = 0.0001.

    1. Budget (get_reroute_budget): (total capacity / 2 / x) * y / utilisation^2, utilisation = sum of loads / sum of
       capacities over every directed link, all in Gbit/s.
    2. Bundles (check_bundles): parallel cables between the same routers with the same weight. Going through the
       members in order, a member sleeps if the cumulative load of the members so far, over their cumulative capacity,
       stays within 1 - margin in both directions; the last member always stays awake. The bundle then counts as one
       cable whose capacity is that of its awake members. Kept as published although the rule does not check that
       the awake members can carry the bundle's load: two 10G members at 5G each -> one sleeps, the other runs at 100%.
    3. Candidates (get_links_to_sleep): a cable (or bundle) is a candidate if neither direction is above 1 - margin of
       its capacity and, at each end, its load leaving that end is below the smallest spare capacity, minus the margin,
       among all links leaving that end (the cable itself included).
    4. Order (optimize_link_sleep): least loaded first, by the load of both directions together.
    5. Greedy (eval_switch.py): put candidates to sleep in that order, skipping any that would split the network,
       and stop at the first one whose load exceeds the budget left.
    6. bundle_to_links: a chosen bundle sleeps whole; otherwise the members picked in step 2 sleep.

Deviations from the original, marked "Deviation" in the code:
- Loads: Hypnos routes its tomogravity traffic matrix over single shortest paths (lib.get_load); this uses the data's
  link loads at t, the loads that matrix is fitted to (for Abilene, the measured OD routed over OSPF). Its dataset
  scripts also cap every scaled load at 70% of capacity (create_graph_*, max_util=0.7); not done here, so under
  scaling Hypnos sees the real loads and its 1 - margin checks can act on them.
- Bundles: the reverse direction of a member is its own reverse link; check_bundles takes the reverse links by
  position among all links between the two routers, which assumes the same order and weights both ways.
- Connectivity: routers must keep reaching each other both ways over the awake links, compared with every cable
  awake (nx.is_connected on the undirected cables in check_connectedness; the same for cables that pair both
  directions on a network that is connected to begin with).

Two variants decide from what comes instead of the loads at t (ntf.evaluation.hypnos runs them):
- HypnosOracle: the loads that actually come, per link the most over t+1 .. t+window (window 1: the step the
  decision is for; 1 + wake delay: until a cable woken now would be back).
- HypnosForecast: forecasts in the layout the RL policy sees (ntf.rl.forecasts), per link the most of the rows that
  cover the coming wake delay (rows_for).
"""
from collections import defaultdict

import numpy as np

from ntf.data.dataset import NetworkData
from ntf.model.base import SleepModel
from ntf.rl.environment import cable_names, components
from ntf.simulator.simulator import Simulator


class Hypnos(SleepModel):
    """Hypnos over the cables of `sim` (built by ntf.rl.environment.build or make_simulator from the same data).
    names: the cables it may return (default all; pass env.names to run it through LinkSleepEnv)."""

    def __init__(self, sim: Simulator, names: list[str] | None = None, link_margin: float = 0.2,
                 budget_scale: float = 1.0, bundle: bool = True, x: float = 250.0, y: float = 1e-4):
        super().__init__(forecasting_model=None)
        if any(len(cable) != 2 for cable in sim.cables):
            raise ValueError("Hypnos needs both directions of every cable")
        self.sim = sim
        self.every = cable_names(sim)
        self.names = list(self.every if names is None else names)
        self.margin, self.budget_scale, self.bundle, self.x, self.y = link_margin, budget_scale, bundle, x, y
        self.cap = sim.capacity / 1e9  # Gbit/s, as Hypnos
        self.whole = components(sim, ())

        # Each cable as (lower router, higher router, link lower -> higher, link higher -> lower), so that parallel
        # cables line up the same way.
        self.ends, self.fwd, self.bwd = [], [], []
        for links in sim.cables:
            first = links[0] if sim.links[links[0], 0] < sim.links[links[0], 1] else links[1]
            other = links[1] if first == links[0] else links[0]
            self.ends.append(tuple(sim.links[first]))
            self.fwd.append(first)
            self.bwd.append(other)
        groups = defaultdict(list)  # check_bundles: same two routers, same weight
        for c, (a, b) in enumerate(self.ends):
            groups[a, b, float(sim.weights[self.fwd[c]])].append(c)
        # Units the greedy works on: a bundle (several cables) or a single cable, in cable order.
        self.units = [members for members in groups.values() if bundle and len(members) > 1]
        bundled = {c for members in self.units for c in members}
        self.units += [[c] for c in range(len(sim.cables)) if c not in bundled]
        self.units.sort(key=lambda members: members[0])
        self._data: NetworkData | None = None
        self._loads: np.ndarray | None = None

    def _decide(self, state: NetworkData, traffic, off: set[str]) -> set[str]:
        """
        Unused: SleepModel.decide hands _decide a (steps, N, N) traffic matrix without the step, with parallel links
        summed; Hypnos needs the load of every link at t, parallel links apart (its bundles), so decide() is overridden instead.
        """
        raise NotImplementedError("Hypnos decides in decide(state, t, off)")

    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        if state is not self._data:
            if len(state.links) != len(self.sim.links):
                raise ValueError("state and the simulator have different links")
            self._data = state
            self._loads = np.nan_to_num(state.loads[state.links.link].to_numpy())  # Gbit/s, simulator link order
        # Deviation: the data's all-on link loads at t, not a traffic matrix re-routed over shortest paths, and no
        # 70% cap on scaled loads (see the module docstring).
        asleep = self.choose(self._loads[t])
        return {self.every[c] for c in asleep} & set(self.names)

    def choose(self, load: np.ndarray) -> set[int]:
        """The cables (simulator ids) Hypnos puts to sleep given the load (Gbit/s) of every directed link."""
        cap, margin = self.cap, self.margin

        # 1. get_network_util + get_reroute_budget, on the whole network before bundling.
        util = load.sum() / cap.sum()
        budget = self.budget_scale * (cap.sum() / 2 / self.x) * self.y / util ** 2 if util > 0 else np.inf

        # 2. check_bundles. Each unit gets its load and capacity per direction (lower -> higher, higher -> lower).
        partial = set()  # members asleep inside a bundle that is not chosen as a whole
        units = []
        for members in self.units:
            f, b = [self.fwd[c] for c in members], [self.bwd[c] for c in members]
            awake = list(members)
            if len(members) > 1:
                t1 = t2 = c1 = c2 = 0.0
                sleeps = []
                for fi, bi in zip(f, b):
                    t1, c1, t2, c2 = t1 + load[fi], c1 + cap[fi], t2 + load[bi], c2 + cap[bi]
                    sleeps.append(not (t1 / c1 > 1 - margin or t2 / c2 > 1 - margin))
                sleeps[-1] = False
                partial |= {c for c, s in zip(members, sleeps) if s}
                awake = [c for c, s in zip(members, sleeps) if not s]
            units.append({"members": members, "ends": self.ends[members[0]],
                          "load": (load[f].sum(), load[b].sum()),
                          "cap": (cap[[self.fwd[c] for c in awake]].sum(), cap[[self.bwd[c] for c in awake]].sum())})

        # 3. get_links_to_sleep: per router, the smallest spare capacity above the margin among the links leaving it.
        spare = defaultdict(lambda: np.inf)
        for u in units:
            (a, b), (la, lb), (ca, cb) = u["ends"], u["load"], u["cap"]
            spare[a] = min(spare[a], max(0.0, ca - la - margin * ca))
            spare[b] = min(spare[b], max(0.0, cb - lb - margin * cb))
        candidates = []
        for u in units:
            (a, b), (la, lb), (ca, cb) = u["ends"], u["load"], u["cap"]
            if la / ca > 1 - margin or lb / cb > 1 - margin:
                continue
            if la < spare[a] and lb < spare[b]:
                candidates.append(u)

        # 4. optimize_link_sleep: least loaded first (ties: cable order, where Hypnos compares edge tuples).
        candidates.sort(key=lambda u: (u["load"][0] + u["load"][1], u["members"][0]))

        # 5. The greedy of eval_switch.py: stop at the first candidate over budget, skip any that splits the network.
        chosen: set[int] = set()
        for u in candidates:
            score = u["load"][0] + u["load"][1]
            if budget - score < 0:
                break
            trial = chosen | set(u["members"])
            # Deviation: strong connectivity of the directed links, compared with every cable awake.
            if components(self.sim, trial) > self.whole:
                continue
            budget -= score
            chosen = trial

        # 6. bundle_to_links: chosen bundles sleep whole, the others keep the members step 2 picked.
        return chosen | partial


class HypnosOracle(Hypnos):
    """Hypnos deciding from the link loads that actually come: per link the most over t+1 .. t+window."""

    def __init__(self, sim: Simulator, names: list[str] | None, window: int):
        super().__init__(sim, names)
        self.window = window

    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        if state is not self._data:
            super().decide(state, t, off)  # caches the state's loads in self._loads
        ahead = self._loads[t + 1:t + 1 + self.window]
        asleep = self.choose(ahead.max(axis=0) if len(ahead) else self._loads[t])
        return {self.every[c] for c in asleep} & set(self.names)


def rows_for(wake_steps: int) -> list[int]:
    """
    The rows of a forecast file in the RL layout (5-minute t+1, t+2, t+3; the hour containing t+1; the day containing
    t+1) that cover t+1 .. t+1+wake_steps: the 5-minute rows inside that window, and the hour's mean when the window
    is longer than them. No wake delay: row 0; 5 min: rows 0-1; 10 or 15 min: rows 0-2; 60 min: rows 0-3.
    """
    return list(range(min(1 + wake_steps, 3))) + ([3] if wake_steps > 3 else [])


class HypnosForecast(Hypnos):
    """Hypnos deciding from forecasts[t, rows] ((T, k, E) link loads in Gbit/s, simulator link order, already
    multiplied by the demand scale): per link the most of those rows."""

    def __init__(self, sim: Simulator, names: list[str] | None, forecasts: np.ndarray, rows: list[int]):
        super().__init__(sim, names)
        self.forecasts, self.rows = forecasts, rows

    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        load = self.forecasts[t, self.rows].max(axis=0)
        if np.isnan(load).any():
            raise ValueError(f"no forecast at step {t}")
        asleep = self.choose(load)
        return {self.every[c] for c in asleep} & set(self.names)
