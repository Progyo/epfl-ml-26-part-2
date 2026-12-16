"""
SWITCH and SURF from the Hypnos dataset (Röllin, Jacob, Vanbever, HotCarbon '24; Zenodo record 12580396), unpacked
into data/isp/SWITCH and data/isp/SURF by scripts/prepare_data.sh, turned into NetworkData:

    python main.py data switch surf      # -> data/isp/<network>_{loads,imputed,calendar,od}.parquet, _links.csv

Per network: the link loads (Gbit/s, 5-minute steps; links measured at neither end are dropped, and the data starts at
the first step with half the links measured), gaps filled (ntf.data.loader.clean), calendar features, and the
traffic matrix estimated by tomogravity per step, as Hypnos does (ntf.data.traffic_matrix).
"""
import glob
import os

import numpy as np
import pandas as pd


def load_links(topology_csv):
    """Directed links from topology.csv: one row per direction, with a unique `link` id."""
    t = pd.read_csv(topology_csv)
    t = t[t.link_capacity_bps > 0]  # also drops missing capacities (NaN)
    cols = dict(capacity_gbps=t.link_capacity_bps.to_numpy() / 1e9, weight=t.igp_weight.fillna(2000).to_numpy())
    fwd = pd.DataFrame(dict(src=t.node_1, src_intf=t.interface_1, dst=t.node_2, dst_intf=t.interface_2, **cols))
    bwd = pd.DataFrame(dict(src=t.node_2, src_intf=t.interface_2, dst=t.node_1, dst_intf=t.interface_1, **cols))
    links = pd.concat([fwd, bwd], ignore_index=True)
    links["link"] = links.src + ":" + links.src_intf + "->" + links.dst + ":" + links.dst_intf
    return links


def _link_loads(links, inp, out):
    """inp/out: (steps x endpoint) traffic into / out of each (node, interface) in Gbit/s.
    Link src->dst = mean of `out` at the src end and `in` at the dst end, ignoring a missing end."""
    a = out.reindex(columns=pd.MultiIndex.from_frame(links[["src", "src_intf"]])).to_numpy()
    b = inp.reindex(columns=pd.MultiIndex.from_frame(links[["dst", "dst_intf"]])).to_numpy()
    loads = np.where(np.isnan(a), b, np.where(np.isnan(b), a, (a + b) / 2))
    return pd.DataFrame(loads, index=out.index, columns=links.link)


def load_switch(folder):
    """SWITCH: one CSV per (router, interface) with byte rates in/out every 5 minutes."""
    links = load_links(f"{folder}/topology.csv")
    ends = pd.concat([links[["src", "src_intf"]].set_axis(["node", "intf"], axis=1),
                      links[["dst", "dst_intf"]].set_axis(["node", "intf"], axis=1)]).drop_duplicates()
    inp, out = {}, {}
    for node, intf in ends.itertuples(index=False):
        p = f"{folder}/interfaces/{node}/{intf.replace('/', '_').lower()}.csv"
        if os.path.exists(p):
            d = pd.read_csv(p, usecols=["timestamp", "ifHCInOctets", "ifHCOutOctets"], index_col="timestamp")
            inp[node, intf], out[node, intf] = d.ifHCInOctets * 8 / 1e9, d.ifHCOutOctets * 8 / 1e9
    inp, out = pd.DataFrame(inp), pd.DataFrame(out)
    grid = pd.date_range(pd.to_datetime(out.index.min(), unit="s", utc=True),
                         pd.to_datetime(out.index.max(), unit="s", utc=True), freq="5min")
    inp.index = out.index = pd.to_datetime(out.index, unit="s", utc=True)
    return _link_loads(links, inp.reindex(grid), out.reindex(grid)), links


def load_surf(folder):
    """SURF: one CSV per timestamp with bit rates per (node_1, node_2, interface_2). Each row is the end at
    node_2 / interface_2, with in/out seen from node_1 (so they are swapped here), as in Hypnos."""
    frames = []
    for p in sorted(glob.glob(f"{folder}/link_traffic/*.csv")):
        d = pd.read_csv(p, usecols=["node_2", "interface_2", "in_bps", "out_bps"])
        if len(d):  # 72 header-only files (no data collected) become missing steps on the grid
            frames.append(d.assign(time=pd.Timestamp(os.path.basename(p)[:-4])))
    d = pd.concat(frames)
    wide = d.pivot_table(index="time", columns=["node_2", "interface_2"], values=["in_bps", "out_bps"], aggfunc="mean")
    grid = pd.date_range(wide.index.min(), wide.index.max(), freq="5min")
    wide = wide.reindex(grid) / 1e9
    links = load_links(f"{folder}/topology.csv")
    return _link_loads(links, inp=wide["out_bps"], out=wide["in_bps"]), links


def calendar_features(index, tz, holidays=(), phases=None):
    """Per step: local hour (fractional), day of week (0 = Monday), public holiday flag, and one 0/1 column per
    named phase {name: (first day, last day)} in local dates (e.g. exam period, lecture period)."""
    local = index.tz_convert(tz)
    day = local.tz_localize(None).normalize()
    cal = pd.DataFrame(dict(hour=local.hour + local.minute / 60, dow=local.dayofweek,
                            holiday=day.isin(pd.to_datetime(list(holidays))).astype(int)), index=index)
    for name, (first, last) in (phases or {}).items():
        cal[name] = ((day >= first) & (day <= last)).astype(int)
    return cal


TRAIN_FRAC = 0.7  # gap-fill profiles use only this first part of the time axis
STEPS_PER_WEEK = 7 * 24 * 12
NETWORKS = {
    "switch": dict(
        load=load_switch, folder="SWITCH", tz="Europe/Zurich",
        holidays=["2024-01-01", "2024-01-02"],  # New Year, Berchtoldstag
        # Swiss universities (EPFL exams 15 Jan - 3 Feb, ETH/UZH until mid-Feb; spring lectures from 19 Feb).
        # Before 15 Jan = Christmas break.
        phases={"exams": ("2024-01-15", "2024-02-16"), "lectures": ("2024-02-19", "2024-06-01")}),
    "surf": dict(
        load=load_surf, folder="SURF", tz="Europe/Amsterdam",
        holidays=["2024-04-01"],  # Easter Monday
        phases={}),
}


def build(name: str, root: str = "data/isp") -> None:
    """Writes {root}/{name}_* from the raw files in {root}/{NETWORKS[name]['folder']}."""
    from ntf.data.dataset import NetworkData
    from ntf.data.loader import clean
    from ntf.data.traffic_matrix import estimate_traffic_matrix

    cfg = NETWORKS[name]
    raw, links = cfg["load"](f"{root}/{cfg['folder']}")
    empty = raw.columns[raw.isna().all()]  # no measurement at either end, ever, to drop
    raw, links = raw.drop(columns=empty), links[~links.link.isin(empty)]

    measured = raw.notna().mean(axis=1)
    raw = raw[raw.index >= measured.index[measured >= 0.5][0]]

    loads, _ = clean(raw, raw.index[int(TRAIN_FRAC * len(raw))], STEPS_PER_WEEK)

    calendar = calendar_features(loads.index, cfg["tz"], cfg["holidays"], cfg["phases"])
    od = estimate_traffic_matrix(loads, links)  # tomogravity per step, as Hypnos: on the GPU when there is one
    NetworkData(loads, raw.isna(), links, calendar, od).save(f"{root}/{name}")
