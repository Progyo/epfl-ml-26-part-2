"""Network simulator: replays traffic demand one 5-minute step at a time over the links that are awake.

    sim = Simulator(**abilene(), scale=1.0)
    result = sim.step({6})            # next step with cable 6 (Denver - Kansas City) asleep
    result = sim.loads({6, 9}, t=5)   # what-if at step 5; the clock does not move
    sim = Simulator(**abilene(), sleep_minutes=10, wake_minutes=15)   # step() requests take effect after these

See Simulator for the model and loads() for the result. The heavy loops run in C++ (fast.cpp, built on first import
with the system compiler); without a compiler the numpy code below gives the same results, slower.
"""
import math
import operator
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from ntf.simulator import fast

from ntf.data.graph import Graph
from ntf.data.dataset import NetworkData

DATA = Path(__file__).resolve().parents[3] / "data"
ABILENE = DATA / "abilene"  # the Abilene files from its readme (X01.gz, A, links, ...), next to the SNDlib download
ISP = DATA / "isp"  # SURF and SWITCH, from scripts/prepare_data.sh
BPS_PER_UNIT = 100 * 8 / 300  # readme: "Unit: (100 bytes / 5 minutes)"
TOLERANCE, MAX_ROUNDS = 1e-9, 1000
CACHE_BYTES = 2 ** 30  # memory for saved routings; the least recently used sleep sets go first


def abilene(folder=ABILENE):
    """Abilene as plain arrays, ready for Simulator(**abilene()).

    od_bps: (steps, 12, 12) from every X??.gz in the folder, weeks in order; [t, i, j] = traffic entering at
    router i and leaving at router j, in bit/s (of the 5 values per pair, the first is the real one).
    links: (30, 2) router indices of the real links, in `links` file order.
    capacity_bps, weights: per link, from the topo file (which gives capacity in kbit/s). names: the 12 routers.
    """
    routers, specs = _topo(folder)
    names = list(routers)
    real = [line.split()[0].split(",") for line in _lines(Path(folder, "links")) if line.split()[2] == "0"]
    weeks = sorted(Path(folder).glob("X[0-9][0-9].gz"))
    if not weeks:
        raise FileNotFoundError(f"No traffic files (X01.gz, X02.gz, ...) in {folder}")
    od = np.concatenate([np.loadtxt(week, ndmin=2)[:, 0::5] for week in weeks])
    return {"od_bps": od.reshape(len(od), len(names), len(names)) * BPS_PER_UNIT,
            "links": np.array([[names.index(a), names.index(b)] for a, b in real]),
            "capacity_bps": np.array([specs[a, b][0] * 1000 for a, b in real]),
            "weights": np.array([specs[a, b][1] for a, b in real]),
            "names": names}


def isp(folder, start=None, steps=288):
    """SURF or SWITCH (the Hypnos dataset in data/isp, told apart by its files) as arrays for Simulator(**isp(...)).

    The real topology, read with the team's loaders (cables with no capacity dropped, missing weights = 2000).
    od_bps is a STAND-IN: these datasets only have link loads, so it is the gravity model Hypnos starts from,
    load_in[i] * load_out[j] / sum(load_out), where traffic entering (leaving) the network at a router = 50% of the
    traffic on its outgoing (incoming) links. Missing link loads count as 0.
    start: first step, e.g. "2024-04-03" (UTC); default the first step at which at least half the links report.
    """
    import pandas as pd  # with the team's loaders: needed here only, not for Abilene
    from ntf.data.isp import load_surf, load_switch
    loads, table = (load_surf if Path(folder, "link_traffic").is_dir() else load_switch)(folder)
    first = loads.notna().mean(axis=1).ge(0.5).idxmax() if start is None else pd.Timestamp(start, tz="UTC")
    loads = loads.loc[first:].iloc[:steps].fillna(0).to_numpy() * 1e9  # Gbit/s -> bit/s
    if not len(loads):
        raise ValueError(f"No data from {first}: {folder} ends earlier")
    names = sorted(set(table.src) | set(table.dst))
    index = {name: i for i, name in enumerate(names)}
    links = np.array([table.src.map(index), table.dst.map(index)]).T
    sends, receives = np.zeros((len(links), len(names))), np.zeros((len(links), len(names)))
    sends[np.arange(len(links)), links[:, 0]] = receives[np.arange(len(links)), links[:, 1]] = 1
    enter, leave = 0.5 * loads @ sends, 0.5 * loads @ receives  # Hypnos: get_in_out_load(perc=0.5)
    total = leave.sum(axis=1)[:, None, None]
    od = np.divide(enter[:, :, None] * leave[:, None, :], total, out=np.zeros((len(loads),) + (len(names),) * 2),
                   where=total > 0)
    half = len(links) // 2  # the team's loader lists every cable one way, then all of them the other way
    return {"od_bps": od, "links": links, "capacity_bps": table.capacity_gbps.to_numpy() * 1e9,
            "weights": table.weight.to_numpy(), "names": names, "cables": [(i, i + half) for i in range(half)]}


def places(folder=ABILENE):
    """Router name -> (city, latitude, longitude), for the map."""
    return _topo(folder)[0]


class Simulator:
    """Replays traffic demand one step at a time over the links that are awake.

    Links sleep as cables (both directions together; ids 0 to len(cables) - 1) or, with one_way=True, as single
    directions (ids 0 to len(links) - 1, the order of `links`). Cables are given as tuples of link ids, or by default
    pair each link with the next unpaired link going the other way, numbered where their first direction appears.
    Two routers may be joined by several parallel links.
    Routing: shortest paths by weight over the awake links, traffic split equally between equal-cost next hops at
    every router. An overloaded link drops the same share from every pair crossing it; a pair with no path loses
    everything; traffic from a router to itself never crosses a link and is never lost.
    Delays (step() only; loads() is a what-if with none): asked to sleep, a link carries traffic for sleep_minutes more;
    asked to wake, it carries nothing for wake_minutes more. A link counts as up in a step only if it is up all of it,
    so shut-offs round down and wake-ups round up to whole steps of step_minutes. A request that reverses a change
    under way cancels it (reverse="cancel") or waits for it to finish, then starts (reverse="finish").
    State, per one-way link: on, and switch_at (the step it switches at, -1 if no change is under way).
    """

    def __init__(self, od_bps, links, capacity_bps, weights, scale=1.0, *, names=None, cables=None, start=0,
                 sleep_minutes=0, wake_minutes=0, step_minutes=5, reverse="cancel"):
        self.od = _numbers(od_bps, "od_bps")
        if self.od.ndim != 3 or self.od.shape[1] != self.od.shape[2]:
            raise ValueError("od_bps must be (steps, n, n): step x source router x destination router, "
                             f"got shape {self.od.shape}")
        if (self.od < 0).any():
            raise ValueError(f"od_bps has negative values at [step, row, col] {np.argwhere(self.od < 0)[:5].tolist()}")
        n = self.n = self.od.shape[1]
        self.links = np.array(links)
        if (self.links.ndim != 2 or self.links.shape[1] != 2 or not np.issubdtype(self.links.dtype, np.integer)
                or not ((self.links >= 0) & (self.links < n)).all()):
            raise ValueError(f"links must be (E, 2) pairs of router indices 0-{n - 1}")
        pairs = list(map(tuple, self.links.tolist()))
        if any(a == b for a, b in pairs):
            raise ValueError("links must join two different routers")
        self.capacity = _numbers(capacity_bps, "capacity_bps", (len(pairs),))
        self.weights = _numbers(weights, "weights", (len(pairs),))
        if (self.capacity <= 0).any() or (self.weights <= 0).any():
            raise ValueError("capacity_bps and weights must be above 0")
        self.scale = float(_numbers(scale, "scale", ()))
        if self.scale < 0:
            raise ValueError("scale must be 0 or more")
        self.names = [str(i) for i in range(n)] if names is None else list(names)
        if len(self.names) != n:
            raise ValueError(f"names must have {n} entries, got {len(self.names)}")
        self.t = operator.index(start)
        if not 0 <= self.t < len(self.od):
            raise ValueError(f"start must be a step from 0 to {len(self.od) - 1}")
        sleep, wake, step = (float(_numbers(v, k, ())) for k, v in
                             [("sleep_minutes", sleep_minutes), ("wake_minutes", wake_minutes),
                              ("step_minutes", step_minutes)])
        if sleep < 0 or wake < 0 or step <= 0:
            raise ValueError("sleep_minutes and wake_minutes must be 0 or more, step_minutes above 0")
        if reverse not in ("cancel", "finish"):
            raise ValueError(f'reverse must be "cancel" or "finish", got {reverse!r}')
        self.sleep_steps, self.wake_steps, self.reverse = math.floor(sleep / step), math.ceil(wake / step), reverse
        self.on, self.switch_at = np.ones(len(pairs), dtype=bool), np.full(len(pairs), -1)
        if cables is None:
            self.cables, waiting = [], {}  # waiting: (a, b) -> cables whose a -> b link has no reverse yet
            for k, (a, b) in enumerate(pairs):
                if waiting.get((b, a)):
                    c = waiting[b, a].pop(0)
                    self.cables[c] += (k,)
                else:
                    waiting.setdefault((a, b), []).append(len(self.cables))
                    self.cables.append((k,))
        else:
            self.cables = [tuple(map(operator.index, c)) for c in cables]
            if (sorted(k for c in self.cables for k in c) != list(range(len(pairs)))
                    or any(len(c) == 2 and pairs[c[0]] != pairs[c[1]][::-1] for c in self.cables)
                    or any(len(c) not in (1, 2) for c in self.cables)):
                raise ValueError("cables must hold every link id once: one link, or a link and its reverse")
        self._routes = OrderedDict()

    def step(self, sleeping, one_way=False):
        """Ask for `sleeping` asleep, run the current step t with the links that are on, then move to t + 1.

        Result as loads() (with no delays, the same as loads(sleeping, t)): `sleeping` is the request, `on` what ran.
        Plus switch_in: per one-way link, steps from t until it switches, 0 if no change is under way.
        """
        if self.t >= len(self.od):
            raise IndexError(f"No more steps: the data ends at step {len(self.od) - 1}")
        sleeping = frozenset(sleeping)
        want = np.ones(len(self.links), dtype=bool)
        want[list(self._off(sleeping, one_way))] = False
        t, on, at = self.t, self.on, self.switch_at
        if self.reverse == "cancel":
            at[want == on] = -1
        for _ in range(2):  # finish: a change landing now lets the reverse one start this same step
            start = (at < 0) & (want != on)
            at[start] = t + np.where(want, self.wake_steps, self.sleep_steps)[start]
            land = (at >= 0) & (at <= t)
            on[land] = ~on[land]
            at[land] = -1
        result = self.loads(np.flatnonzero(~on), t, one_way=True)
        self.t += 1
        return result | {"sleeping": sleeping, "switch_in": np.where(at >= 0, at - t, 0)}

    def loads(self, sleeping, t, one_way=False):
        """What step t (an int, or a slice for many steps at once) looks like with `sleeping` asleep. Moves nothing.

        Per step (with a leading step axis for a slice): load, utilisation (load / capacity) and loss (load above
        capacity) per one-way link, in bit/s; delivered, n x n bit/s of each pair's traffic that arrived; lost_pct.
        For the sleep set: on (per one-way link), links_off (one-way links), sleeping (as given), broken (some pair
        has no path), groups (routers that reach each other both ways) and groups_text.
        """
        sleeping = frozenset(sleeping)
        route = self._route(self._off(sleeping, one_way))
        try:
            range(len(self.od))[t]  # checks t, int or slice, against the data
        except IndexError:
            raise IndexError(f"Step {t} is outside the data (0-{len(self.od) - 1})") from None
        delivered = self.od[t].reshape(-1, self.n ** 2) * self.scale  # a copy: all demand, until losses come off
        total = delivered.sum(axis=1)
        # exact unless a link is over capacity
        load = fast.loads(route, delivered) if "order" in route else (route["R"] @ delivered.T).T
        if route["broken"]:
            delivered *= route["keep"]  # pairs with no path: nothing arrives (and they put no load on any link)
        for s in np.flatnonzero((load > self.capacity).any(axis=1)):
            load[s], lost = self._overloaded(delivered[s], route, load[s])
            delivered[s] -= lost
        result = {"load": load, "utilisation": load / self.capacity, "loss": np.maximum(load - self.capacity, 0),
                  "delivered": delivered.reshape(-1, self.n, self.n),
                  "lost_pct": 100 * np.divide(total - delivered.sum(axis=1), total,
                                              out=np.zeros_like(total), where=total > 0)}
        if not isinstance(t, slice):
            result = {k: v[0] for k, v in result.items()}
        return result | {k: route[k] for k in ("on", "links_off", "broken", "groups", "groups_text")} | {
            "sleeping": sleeping}

    def _off(self, sleeping, one_way):
        """Ids as the caller gives them -> frozenset of sleeping one-way link ids."""
        groups = [(k,) for k in range(len(self.links))] if one_way else self.cables
        off = set()
        for x in sleeping:
            try:
                i = operator.index(x)
            except TypeError:
                raise ValueError(f"Sleeping links must be whole-number ids, got {x!r}") from None
            if not 0 <= i < len(groups):
                kind = "one-way link" if one_way else "cable"
                raise ValueError(f"No {kind} {i}: ids go from 0 to {len(groups) - 1}")
            off.update(groups[i])
        return frozenset(off)

    def _route(self, off):
        """Routing with the one-way links `off` asleep, worked out once per sleep set and kept while memory allows.

        Every pair takes the shortest paths by weight over the awake links; a router with several equal-cost next
        hops splits its traffic equally between them. Kept by the C++ backend as each destination's next hops (see
        fast.route), by the numpy code as the paths with their shares and the sparse matrix R (links x pairs):
        R[k, p] = share of pair p's traffic that crosses link k.
        """
        if off in self._routes:
            self._routes.move_to_end(off)
            return self._routes[off]
        n, e = self.n, len(self.links)
        on = np.ones(e, dtype=bool)
        on[list(off)] = False
        if fast.lib:
            route = fast.route(n, self.links, self.weights, on)
            keep = route.pop("reached").T.ravel()  # [source, destination]: pairs with a path, and each router itself
        else:
            route = self._paths(on)
            keep = np.eye(n, dtype=bool).ravel()
            keep[route["pair"]] = True
        on.flags.writeable = False
        groups = _groups(self.names, keep.reshape(n, n))
        route |= {"keep": keep, "on": on, "links_off": len(off), "broken": not keep.all(), "groups": groups,
                  "groups_text": _split_text(groups) if len(groups) > 1 else ""}
        R = route.get("R")  # numpy code only
        arrays = [*route.values()] + ([R.data, R.indices, R.indptr] if R is not None else [])
        route["bytes"] = sum(x.nbytes for x in arrays if isinstance(x, np.ndarray))
        self._routes[off] = route
        while len(self._routes) > 1 and len(self._routes) * route["bytes"] > CACHE_BYTES:  # sizes are alike
            self._routes.popitem(last=False)
        return route

    def _paths(self, on):
        """numpy version of fast.route(), used when the C++ backend cannot be built: pair, share, hops (each path's
        links, padded with len(links)) and R."""
        n, e = self.n, len(self.links)
        awake = np.flatnonzero(on).astype(np.int32)
        a, b, w = self.links[awake, 0], self.links[awake, 1], self.weights[awake]
        lightest = np.full((n, n), np.inf)  # of parallel links, the lightest decides the distance
        np.minimum.at(lightest, (a, b), w)
        dist = dijkstra(csr_array(np.where(np.isfinite(lightest), lightest, 0)), directed=True)  # [from, to]
        # link a -> b is a next hop from a towards d if it starts a shortest path; integer weights tie exactly,
        # the tolerance only absorbs rounding from adding up in a different order
        with np.errstate(invalid="ignore"):  # inf - inf between unreachable routers: not a next hop either way
            k, d = np.nonzero(np.isfinite(dist[b]) & (np.abs(dist[b] + w[:, None] - dist[a]) <= 1e-12 * dist[a]))
        state = a[k] * n + d  # (router, destination)
        order = np.argsort(state, kind="stable")
        state, next_link, next_router = state[order], awake[k][order], b[k][order]
        first = np.searchsorted(state, np.arange(n * n + 1))  # next hops of state s: first[s] to first[s + 1]
        # follow every pair's paths one hop at a time, all pairs at once, splitting at equal-cost next hops
        source, d = np.nonzero(np.isfinite(dist) & ~np.eye(n, dtype=bool))
        pair, at, share = source * n + d, source, np.ones(len(source))
        path, done = np.empty((len(source), 0), dtype=np.int32), []
        while len(pair):
            state = at * n + d
            count = first[state + 1] - first[state]
            row = np.repeat(np.arange(len(pair)), count)
            hop = np.repeat(first[state] - (np.cumsum(count) - count), count) + np.arange(len(row))
            pair, d, share = pair[row], d[row], share[row] / count[row]
            at, path = next_router[hop], np.hstack([path[row], next_link[hop, None]])
            arrived = at == d
            done.append((pair[arrived], share[arrived], path[arrived]))
            pair, d, share, at, path = (x[~arrived] for x in (pair, d, share, at, path))
        width = max((p.shape[1] for *_, p in done), default=1)
        pair = np.concatenate([np.zeros(0, dtype=int)] + [p for p, _, _ in done])
        share = np.concatenate([np.zeros(0)] + [s for _, s, _ in done])
        hops = np.concatenate([np.zeros((0, width), dtype=np.int32)]  # padded with e, a link that passes everything
                              + [np.pad(p, ((0, 0), (0, width - p.shape[1])), constant_values=e) for *_, p in done])
        real = hops < e
        R = csr_array((np.broadcast_to(share[:, None], hops.shape)[real],
                       (hops[real], np.broadcast_to(pair[:, None], hops.shape)[real])), shape=(e, n * n))
        R.sum_duplicates()
        return {"pair": pair, "share": share, "hops": hops, "R": R}

    def _overloaded(self, od, route, full):
        """One step with a link over capacity: (load per link, traffic lost per pair).

        full: the loads if every link passed everything. Each link only sees what got through the links before it on
        each path, and passes capacity / load of it; repeated until those shares stop changing. Later rounds carry
        less than `full`, so only links over capacity in `full` ever drop traffic: paths that avoid them always
        arrive whole and are left out of the loop.

        Deviation (as overload() in fast.cpp): if MAX_ROUNDS plain rounds do not settle, up to 4 * MAX_ROUNDS damped
        rounds follow (the shares move only alpha of the way, alpha halved every MAX_ROUNDS / 2 rounds), and a step
        that still does not settle keeps the last shares with a warning instead of raising. A step that settles in
        the plain rounds is computed exactly as before.
        """
        if "order" in route:  # routed by the C++ backend
            return fast.overload(od, self.capacity, full, route, TOLERANCE, MAX_ROUNDS)
        e = len(self.capacity)
        over = np.append(full > self.capacity, False)  # index e is the padding of short paths
        hit = over[route["hops"]].any(axis=1)
        hops, pair = route["hops"][hit], route["pair"][hit]
        flow = od[pair] * route["share"][hit]  # traffic entering each of those paths
        whole = full - np.bincount(hops.ravel(), np.repeat(flow, hops.shape[1]), minlength=e + 1)[:e]
        ratio = np.ones(e + 1)  # share each link passes

        def step(ratio):
            left = np.cumprod(ratio[hops], axis=1)  # share of a path's traffic left after each hop
            before = np.hstack([np.ones((len(flow), 1)), left[:, :-1]])
            load = whole + np.bincount(hops.ravel(), (flow[:, None] * before).ravel(), minlength=e + 1)[:e]
            new = np.ones(e + 1)
            np.divide(self.capacity, load, out=new[:e], where=load > self.capacity)
            return load, new

        def finish(load, new):
            arrived = flow * np.cumprod(new[hops], axis=1)[:, -1]
            return load, np.bincount(pair, flow - arrived, minlength=self.n ** 2)

        for _ in range(MAX_ROUNDS):
            load, new = step(ratio)
            if np.abs(new - ratio).max() <= TOLERANCE:
                return finish(load, new)
            ratio = new
        alpha, halve = 0.5, max(1, MAX_ROUNDS // 2)
        for i in range(4 * MAX_ROUNDS):
            if i > 0 and i % halve == 0:
                alpha /= 2
            load, new = step(ratio)
            if np.abs(new - ratio).max() <= TOLERANCE:
                return finish(load, new)
            ratio = ratio + alpha * (new - ratio)
        fast.UNSETTLED += 1
        warnings.warn(f"Pass ratios did not settle within {5 * MAX_ROUNDS} rounds (plain and damped); using the "
                      "last ones")
        return finish(load, new)


def _numbers(value, name, shape=None):
    try:
        a = np.array(value, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be numbers: {e}") from None
    if shape is not None and a.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has missing or infinite values at {np.argwhere(~np.isfinite(a))[:5].tolist()}")
    return a


def _topo(folder):
    rows = [line.split() for line in _lines(Path(folder, "topo-2003-04-10.txt"))]
    split = rows.index(["link"])
    routers = {name: (city.rsplit("_", 1)[0].replace("_", " "), float(lat), float(lon))
               for name, city, lat, lon in rows[1:split]}
    specs = {(a, b): (float(cap), float(w)) for a, b, cap, w in rows[split + 1:]}
    return routers, specs


def _lines(path):
    return [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def _groups(names, reach):
    """Groups of routers that can all reach each other in both directions."""
    if reach.all():
        return (tuple(names),)
    both = reach & reach.T
    seen, groups = set(), []
    for i in range(len(names)):
        if i not in seen:
            members = np.flatnonzero(both[i]).tolist()
            seen.update(members)
            groups.append(tuple(names[j] for j in members))
    return tuple(groups)


def _split_text(groups):
    """'{STTLng} and the other 11': every group by name except the largest."""
    *small, largest = sorted(groups, key=len)
    parts = ["{" + ", ".join(g) + "}" for g in small] + [f"the other {len(largest)}"]
    return ", ".join(parts[:-1]) + " and " + parts[-1]



def make_simulator(data: NetworkData, graph: Graph):
    idx = {n: i for i, n in enumerate(graph.nodes)}
    links = np.c_[data.links.src.map(idx), data.links.dst.map(idx)]
    # Convert from Gbit/s to bit/s
    od = np.nan_to_num(data.od_matrix(graph.nodes)).clip(0) * 1e9      
    return Simulator(od_bps=od, links=links, names=graph.nodes,
                     capacity_bps=data.links.capacity_gbps.to_numpy() * 1e9,
                     weights=data.links.weight.to_numpy())