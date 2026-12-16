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


def routing_matrix(links: pd.DataFrame, nodes: list[str]) -> csr_matrix:
    """
    (E, N * N), sparse: share of each OD pair's traffic (column s * N + d) carried by each link (row, in `links`
    order). Sparse because a pair crosses only the few links on its paths (SWITCH: 0.8% of the entries are nonzero;
    SURF's dense matrix would take 2.5 GB).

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
    parallel = [np.flatnonzero((src == a) & (dst == b)) for a, b in zip(hop_src, hop_dst)]  # links of each hop

    rows, cols, shares = [], [], []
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
            sources = np.flatnonzero(share)
            for h in next_hops:
                flow[:, hop_dst[h]] += share
                k = len(parallel[h])  # each (link, pair) is reached once: a hop is left once per destination
                rows.append(np.repeat(parallel[h], len(sources)))
                cols.append(np.tile(sources * n + d, k))
                shares.append(np.tile(share[sources] / k, k))
    if not rows:
        return csr_matrix((len(links), n * n))
    routing = csr_matrix((np.concatenate(shares), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(len(links), n * n))
    routing.sort_indices()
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


def tomogravity(routing: csr_matrix, x: np.ndarray, prior: np.ndarray, rcond: float = 1e-12) -> np.ndarray:
    """
    One step of Hypnos's `tomogravity`: the matrix closest to the prior, weighted by w = sqrt(prior), whose routed
    loads best match the measured loads `x`: prior + w * c, with c the minimum-norm least-squares solution of
    (routing * w) c = x - routing @ prior.

    Deviation: Hypnos solves that E x P system directly (torch.linalg.lstsq on routing * w). This computes the same
    solution through the E x E matrix G = routing diag(prior) routing^T, since the pseudo-inverse of M = routing * w
    is M^T (M M^T)^+: c = w * routing^T G^+ r, so the result is prior * (1 + routing^T G^+ r). On SWITCH that is 24x
    faster (0.03 s instead of 0.70 s per step) and never builds the dense E x P matrix (2.5 GB on SURF). G squares the
    condition number, so its eigenvalues below `rcond` x the largest count as zero; on 48 SWITCH steps the result
    differs from lstsq's by at most 3.8e-6 of the total traffic (after negatives are set to 0), with the same load
    residual.
    """
    r = x - routing @ prior
    lam, vectors = np.linalg.eigh((routing.multiply(prior) @ routing.T).toarray())
    keep = lam > rcond * lam[-1]
    y = vectors[:, keep] @ ((vectors[:, keep].T @ r) / lam[keep])
    return prior * (1 + routing.T @ y)


def fit_to_loads(t, x, routing, order, tol, max_sweeps):
    """
    Hypnos's correction loop in `get_traffic_matrix`, for many steps at once: sweep over the links and rescale the
    pairs crossing each one so its load matches. A step stops once every link is within `tol`, or after `max_sweeps`
    sweeps; steps that have stopped are left unchanged, so each step ends exactly as it would alone.
    `routing`: the sparse matrix of `routing_matrix`, whose row e lists the pairs crossing link e and their shares.
    """
    active = np.abs((routing @ t.T).T - x).max(axis=1) > tol
    for _ in range(max_sweeps):
        if not active.any():
            break
        for e in order:
            pairs = routing.indices[routing.indptr[e]:routing.indptr[e + 1]]
            carried = t[:, pairs] @ routing.data[routing.indptr[e]:routing.indptr[e + 1]]
            rescale = active & (carried != 0)
            factor = np.ones(len(t))
            factor[rescale] = x[rescale, e] / carried[rescale]
            t[:, pairs] *= factor[:, None]
        active &= np.abs((routing @ t.T).T - x).max(axis=1) > tol
    return t


def gram_operator(routing: csr_matrix) -> csr_matrix:
    """
    (E * E, N * N), sparse: for a step with prior p, the matrix G = routing diag(p) routing^T of `tomogravity`,
    flattened, is this @ p. Entry (e * E + f, k) is routing[e, k] * routing[f, k], for every two links e, f that
    pair k crosses (SWITCH: 1.7 million entries, SURF: 11 million).
    """
    n_links, n_pairs = routing.shape
    csc = routing.tocsc()
    csc.sort_indices()
    count = np.diff(csc.indptr)  # links each pair crosses
    pair = np.repeat(np.arange(n_pairs), count)  # pair of each nonzero
    partners = count[pair]  # nonzeros in its pair's column, itself included
    left = np.repeat(np.arange(csc.nnz), partners)
    right = csc.indptr[pair[left]] + np.arange(len(left)) - np.repeat(np.cumsum(partners) - partners, partners)
    rows = csc.indices[left].astype(np.int64) * n_links + csc.indices[right]
    return csr_matrix((csc.data[left] * csc.data[right], (rows, pair[left])), shape=(n_links * n_links, n_pairs))


def _sparse_tensor(m: csr_matrix, device):
    import torch

    m = m.tocsr()
    m.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(m.indptr.astype(np.int64)),
                                   torch.from_numpy(m.indices.astype(np.int64)),
                                   torch.from_numpy(m.data.astype(np.float64)), size=m.shape, device=device,
                                   check_invariants=False)  # built by scipy, sorted: valid


def _tomogravity_torch(routing, routing_t, gram, x, prior, rcond):
    """`tomogravity` for a batch of steps (B, E) and (B, N * N) on the GPU; G comes from `gram_operator`."""
    import torch

    n_links = x.shape[1]
    r = x - (routing @ prior.T).T
    lam, vectors = torch.linalg.eigh((gram @ prior.T).T.reshape(-1, n_links, n_links))  # ascending, per step
    keep = lam > rcond * lam[:, -1:]
    inverse = torch.where(keep, 1 / lam, torch.zeros_like(lam))
    y = vectors @ (inverse * (vectors.mT @ r[:, :, None])[:, :, 0])[:, :, None]
    return prior * (1 + (routing_t @ y[:, :, 0].T).T)


def _fit_to_loads_torch(t, x, routing, links, tol, max_sweeps):
    """`fit_to_loads` on the GPU, the same sweeps; `links`: (e, pairs, shares) per link, in fitting order."""
    import torch

    def off():
        return ((routing @ t.T).T - x).abs().amax(dim=1) > tol

    active = off()
    for _ in range(max_sweeps):
        if not active.any():
            break
        for e, pairs, shares in links:
            sub = t[:, pairs]
            carried = sub @ shares
            factor = torch.where(active & (carried != 0), x[:, e] / carried, 1.0)
            t[:, pairs] = sub * factor[:, None]
        active &= off()
    return t


def _estimate_torch(x_all, od, routing, order, src, dst, n, perc, tol, max_sweeps, chunk, device, rcond=1e-12):
    """Fills `od` (T, N * N) as the NumPy loop of `estimate_traffic_matrix` does, on `device` in float64."""
    import torch

    n_links = routing.shape[0]
    on_device = _sparse_tensor(routing, device)
    on_device_t = _sparse_tensor(routing.T, device)
    gram = _sparse_tensor(gram_operator(routing), device)
    links = [(e, torch.as_tensor(routing.indices[routing.indptr[e]:routing.indptr[e + 1]], device=device),
              torch.as_tensor(routing.data[routing.indptr[e]:routing.indptr[e + 1]], device=device))
             for e in order if routing.indptr[e + 1] > routing.indptr[e]]  # a link no pair crosses is never rescaled
    batch = max(1, 2 ** 26 // (n_links * n_links))  # steps per eigh call: G and its eigenvectors near 0.5 GB each
    with torch.no_grad():
        for start in range(0, len(x_all), chunk):
            x = torch.tensor(x_all[start:start + chunk], device=device)  # a copy: x_all may be read-only
            prior = torch.from_numpy(gravity_prior(x_all[start:start + chunk], src, dst, n, perc)).to(device)
            t = torch.empty_like(prior)
            for i in range(0, len(x), batch):
                t[i:i + batch] = _tomogravity_torch(on_device, on_device_t, gram, x[i:i + batch], prior[i:i + batch],
                                                    rcond)
            del prior
            t.clamp_(min=0.0)
            od[start:start + chunk] = _fit_to_loads_torch(t, x, on_device, links, tol, max_sweeps).cpu().numpy()
            del t


def estimate_traffic_matrix(loads: pd.DataFrame, links: pd.DataFrame, perc: float = 0.5, tol: float = 8e-13,
                            max_sweeps: int = 20, chunk: int | None = None, device: str | None = None) -> pd.DataFrame:
    """
    (T, E) link loads in Gbit/s -> (T, N * N) traffic matrix in Gbit/s, columns "src->dst" (see `od_columns`).

    Per step, as Hypnos: gravity prior, tomogravity, negative entries set to 0, then the correction loop.
    `tol` is Hypnos's 1e-4 in its unit (bytes/s), in Gbit/s. Pairs i -> i never cross a link and keep the prior.

    `device`: "cpu" runs the NumPy functions above, `chunk` steps at a time (default: at most 512, fewer when there
    are many pairs, so one chunk of the matrix stays near 128 MB). A torch device such as "cuda" (the default when
    torch sees a GPU) runs the same steps in float64 there, `chunk` steps at a time (default: at most 4096, so one
    chunk stays near 1 GB). Deviation, for speed only: the eigendecompositions take 1.6 ms per step on an RTX 4090
    instead of 27 ms on a 12-core cloud CPU (SWITCH; SURF: 25 ms instead of 255 ms), and the correction loop runs on
    the GPU too. G is built for many steps at once through `gram_operator`. The results equal the NumPy path's up to
    floating-point rounding (other summation orders and eigensolver).
    """
    nodes = node_order(links)
    n = len(nodes)
    index = {name: k for k, name in enumerate(nodes)}
    src, dst = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()
    routing = routing_matrix(links, nodes)
    order = np.lexsort((links.dst_intf, links.src_intf, links.dst, links.src))  # Hypnos fits links in sorted order
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"

    x_all = loads[links.link].to_numpy(dtype=float)
    # Column-major (one contiguous column per pair), so the DataFrame and pyarrow's parquet writer use this memory
    # as it is: no copy of the whole matrix (3.7 GB on SWITCH) when it is wrapped or saved.
    od = np.empty((n * n, len(x_all))).T
    if device == "cpu":
        chunk = chunk or max(1, min(512, 2 ** 24 // (n * n)))
        for start in range(0, len(x_all), chunk):
            x = x_all[start:start + chunk]
            prior = gravity_prior(x, src, dst, n, perc)
            t = np.maximum(np.stack([tomogravity(routing, xi, pi) for xi, pi in zip(x, prior)]), 0.0)
            od[start:start + chunk] = fit_to_loads(t, x, routing, order, tol, max_sweeps)
    else:
        chunk = chunk or max(1, min(4096, 2 ** 27 // (n * n)))
        _estimate_torch(x_all, od, routing, order, src, dst, n, perc, tol, max_sweeps, chunk, device)
    return pd.DataFrame(od, index=loads.index, columns=od_columns(nodes), copy=False)
