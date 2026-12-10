"""Traffic matrices estimated from link loads with tomogravity, following Hypnos's `get_traffic_matrix`
(third_party/hypnos/Lib/lib.py and Lib/tomogravity.py)."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def node_order(links: pd.DataFrame) -> list[str]:
    """
    Routers in the order every (N, N) matrix uses: sorted by name (as `to_link_matrix` and Hypnos).
    """
    return sorted(set(links.src) | set(links.dst))


def od_columns(nodes: list[str]) -> list[str]:
    """
    Column names of the (T, N * N) traffic matrix: "src->dst", row-major in `nodes` order.
    """
    return [f"{s}->{d}" for s in nodes for d in nodes]


def routing_matrix(links: pd.DataFrame, nodes: list[str]) -> np.ndarray:
    """
    (E, N * N): share of each OD pair's traffic (column s * N + d) carried by each link (row, in `links` order).

    Shortest paths on the IGP weights between routers, split equally over equal-cost paths. On each hop the traffic
    is split equally over all parallel links between the two routers, as Hypnos does with bundles.
    """
    n = len(nodes)
    index = {name: k for k, name in enumerate(nodes)}
    src, dst = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()

    # Router graph: one hop per router pair, costing as much as its cheapest parallel link.
    cost = np.full((n, n), np.inf)
    np.minimum.at(cost, (src, dst), links.weight.to_numpy(dtype=float))
    hop_src, hop_dst = np.nonzero(np.isfinite(cost))
    hop_cost = cost[hop_src, hop_dst]
    distance = dijkstra(csr_matrix((hop_cost, (hop_src, hop_dst)), shape=(n, n)))

    routing = np.zeros((len(links), n * n))
    sources = np.arange(n)
    for d in range(n):
        to_d = distance[:, d]
        # A hop u -> v is on a shortest path to d when it closes the remaining distance exactly.
        on_path = np.isfinite(to_d[hop_src]) & np.isclose(to_d[hop_src], hop_cost + to_d[hop_dst])
        flow = np.eye(n)  # flow[s, r]: traffic from source s currently at router r
        for r in np.argsort(-np.where(np.isfinite(to_d), to_d, -1)):  # farthest first: upstream before downstream
            next_hops = np.flatnonzero(on_path & (hop_src == r))
            if r == d or not len(next_hops):
                continue
            share = flow[:, r] / len(next_hops)
            for h in next_hops:
                flow[:, hop_dst[h]] += share
                parallel = np.flatnonzero((src == r) & (dst == hop_dst[h]))
                routing[np.ix_(parallel, sources * n + d)] += share / len(parallel)
    return routing


def gravity_prior(x: np.ndarray, src: np.ndarray, dst: np.ndarray, n: int, perc: float) -> np.ndarray:
    """
    (B, E) link loads -> (B, N * N) gravity estimate, as Hypnos's `get_in_out_load` and `create_vectors`.

    A share `perc` of each router's outgoing link traffic enters the network there, and the same share of its incoming
    link traffic leaves there. Traffic from i to j is then entering(i) * leaving(j) / total leaving.
    """
    sent, received = np.zeros((len(x), n)), np.zeros((len(x), n))
    np.add.at(sent, (slice(None), src), x)
    np.add.at(received, (slice(None), dst), x)
    entering, leaving = perc * sent, perc * received
    total = leaving.sum(axis=1)[:, None, None]
    prior = np.divide(entering[:, :, None] * leaving[:, None, :], total,
                      out=np.zeros((len(x), n, n)), where=total > 0)  # a step with no traffic stays all zero
    return prior.reshape(len(x), n * n)


def tomogravity(routing: np.ndarray, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """
    One step of Hypnos's `tomogravity`: the matrix closest to the prior, weighted by sqrt(prior), whose routed
    loads best match the measured loads `x` (minimum-norm least squares).
    """
    w = np.sqrt(prior)
    correction = np.linalg.lstsq(routing * w, x - routing @ prior, rcond=None)[0]
    return prior + w * correction


def fit_to_loads(t, x, routing, crossing, order, tol, max_sweeps):
    """
    Hypnos's correction loop in `get_traffic_matrix`, for many steps at once: sweep over the links and rescale the
    pairs crossing each one so its load matches. A step stops once every link is within `tol`, or after `max_sweeps`
    sweeps; steps that have stopped are left unchanged, so each step ends exactly as it would alone.
    """
    active = np.abs(t @ routing.T - x).max(axis=1) > tol
    for _ in range(max_sweeps):
        if not active.any():
            break
        for e in order:
            pairs = crossing[e]
            carried = t[:, pairs] @ routing[e, pairs]
            rescale = active & (carried != 0)
            factor = np.ones(len(t))
            factor[rescale] = x[rescale, e] / carried[rescale]
            t[:, pairs] *= factor[:, None]
        active &= np.abs(t @ routing.T - x).max(axis=1) > tol
    return t


def estimate_traffic_matrix(loads: pd.DataFrame, links: pd.DataFrame, perc: float = 0.5, tol: float = 8e-13,
                            max_sweeps: int = 20, chunk: int = 512) -> pd.DataFrame:
    """
    (T, E) link loads in Gbit/s -> (T, N * N) traffic matrix in Gbit/s, columns "src->dst" (see `od_columns`).

    Per step, as Hypnos: gravity prior, tomogravity, negative entries set to 0, then the correction loop.
    `tol` is Hypnos's 1e-4 in its unit (bytes/s), in Gbit/s. Pairs i -> i never cross a link and keep the prior.
    """
    nodes = node_order(links)
    n = len(nodes)
    index = {name: k for k, name in enumerate(nodes)}
    src, dst = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()
    routing = routing_matrix(links, nodes)
    crossing = [np.flatnonzero(row) for row in routing]  # OD pairs that cross each link
    order = np.lexsort((links.dst_intf, links.src_intf, links.dst, links.src))  # Hypnos fits links in sorted order

    x_all = loads[links.link].to_numpy(dtype=float)
    od = np.empty((len(x_all), n * n))
    for start in range(0, len(x_all), chunk):
        x = x_all[start:start + chunk]
        prior = gravity_prior(x, src, dst, n, perc)
        t = np.maximum(np.stack([tomogravity(routing, xi, pi) for xi, pi in zip(x, prior)]), 0.0)
        od[start:start + chunk] = fit_to_loads(t, x, routing, crossing, order, tol, max_sweeps)
    return pd.DataFrame(od, index=loads.index, columns=od_columns(nodes))
