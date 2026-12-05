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
