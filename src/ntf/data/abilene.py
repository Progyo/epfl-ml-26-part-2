"""Abilene as NetworkData, read straight from the cesnet-tszoo h5 (no download, no cesnet_tszoo call).

12 routers, 30 directed backbone links (15 cables), 5-minute steps from March to September 2004. Only the steps with
data are kept (48,096 of the 55,872 on the grid; the gaps are skipped, as in the forecasting benchmarks), so two
consecutive rows can be more than 5 minutes apart; the index holds the real times (UTC).

od: the measured traffic matrix (`realOD`, unit 100 bytes per 5 minutes) in Gbit/s. loads: what every link carries
with all links up, i.e. od routed over the published OSPF routing (`/routing`, single paths). Router numbering and
routing follow experiments/benchmarks/traffic_matrix._abilene_topology; glitch repair follows _repair_glitches there.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tables

from ntf.data.dataset import NetworkData
from ntf.data.isp import calendar_features

H5 = (Path(__file__).resolve().parents[3]
      / "data/tszoo/databases/Abilene/Abilene-node2node-backbone_network-5_minutes.h5")
GBPS_PER_UNIT = 100 * 8 / 300 / 1e9  # realOD: 100 bytes per 5 minutes
GLITCH_FACTOR = 10  # as experiments/benchmarks/traffic_matrix.GLITCH_FACTOR


def load_abilene(path=H5, repair_glitches=True) -> NetworkData:
    with tables.open_file(str(path), "r") as h5:
        table = h5.get_node("/backbone_network/agg_5_minutes")
        pair_ids, row_slots, values = table.col("ts_id"), table.col("id_time"), table.col("realOD")
        ends = h5.get_node("/source_and_destination").read()
        routing = h5.get_node("/routing").read()
        link_rows = h5.get_node("/links").read()
        capacity = h5.get_node("/capacity").read()
        ospf = h5.get_node("/ospf").read()
        times = h5.get_node("/times/times_5_minutes").read()

    # Router names <-> the 1-based numbers of /source_and_destination, matched through the routing table.
    pair_of = {int(r["ts_id"]): (int(r["source"]), int(r["destination"])) for r in ends}
    number = {}
    for row in routing:
        source, destination = pair_of[int(row["dmd_index"]) - 1]
        for name, k in ((row["dmd_node_x"].decode(), source), (row["dmd_node_y"].decode(), destination)):
            if number.setdefault(name, k) != k:
                raise ValueError(f"Inconsistent Abilene node numbering for {name!r}")
    name_of = {k: name for name, k in number.items()}

    slots = np.unique(row_slots)
    od = np.full((len(slots), len(ends)), np.nan)
    od[np.searchsorted(slots, row_slots), pair_ids] = values
    glitch = _repair_glitches(od) if repair_glitches else np.zeros(od.shape, dtype=bool)
    od = np.nan_to_num(od) * GBPS_PER_UNIT

    links = pd.DataFrame({"src": [r["node_x"].decode() for r in capacity],
                          "dst": [r["node_y"].decode() for r in capacity],
                          "capacity_gbps": capacity["capacity_kbps"] / 1e6})
    weight = {(r["node_x"].decode(), r["node_y"].decode()): float(r["OSPF"]) for r in ospf}
    links["weight"] = [weight[s, d] for s, d in zip(links.src, links.dst)]
    links["link"] = links.src + "->" + links.dst

    # (link, pair): share of each pair's traffic on each backbone link. /links also lists the access links of every
    # router ('inbound', 'outbound'); only the 'internal' ones are backbone links.
    position = {(s, d): k for k, (s, d) in enumerate(zip(links.src, links.dst))}
    by_index = {int(r["link_index"]): r for r in link_rows}
    route = np.zeros((len(links), len(ends)))
    for row in routing:
        link = by_index[int(row["link_index"])]
        if link["link_type"] == b"internal":
            k = position[link["node_x"].decode(), link["node_y"].decode()]
            route[k, int(row["dmd_index"]) - 1] += row["frac"]

    clock = dict(zip(times["id_time"].tolist(), times["time"].tolist()))
    index = pd.DatetimeIndex(pd.to_datetime([clock[s] for s in slots.tolist()], unit="s", utc=True))
    columns = [f"{name_of[s]}->{name_of[d]}" for s, d in (pair_of[p] for p in range(len(ends)))]
    loads = pd.DataFrame(od @ route.T, index=index, columns=links.link)
    imputed = pd.DataFrame(glitch @ route.T > 0, index=index, columns=links.link)  # a repaired pair crosses it
    return NetworkData(loads, imputed, links, calendar_features(index, "UTC"),
                       pd.DataFrame(od, index=index, columns=columns))


def _repair_glitches(matrix):
    """Values above GLITCH_FACTOR x their pair's 99.9th percentile -> the previous value, in place. Returns where."""
    with np.errstate(invalid="ignore"):
        observed = np.isfinite(matrix).any(axis=0)
        limit = np.full(matrix.shape[1], np.inf)
        limit[observed] = GLITCH_FACTOR * np.nanquantile(matrix[:, observed], 0.999, axis=0)
        hits = np.argwhere(matrix > limit)
    for t, p in hits:  # argwhere is time-ordered, so consecutive glitches inherit a repaired value
        matrix[t, p] = matrix[t - 1, p] if t > 0 else np.nan
    mask = np.zeros(matrix.shape, dtype=bool)
    mask[tuple(hits.T)] = True
    return mask
