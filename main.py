# Builds the forecasting dataset from SWITCH and SURF
from ntf.data.dataset import NetworkData
from ntf.data.isp import calendar_features, load_surf, load_switch
from ntf.data.loader import clean
from ntf.data.traffic_matrix import estimate_traffic_matrix

TRAIN_FRAC = 0.7  # gap-fill profiles use only this first part of the time axis
STEPS_PER_WEEK = 7 * 24 * 12

NETWORKS = {
    "switch": dict(
        load=load_switch, folder="data/isp/SWITCH", tz="Europe/Zurich",
        holidays=["2024-01-01", "2024-01-02"],  # New Year, Berchtoldstag
        # Swiss universities (EPFL exams 15 Jan - 3 Feb, ETH/UZH until mid-Feb; spring lectures from 19 Feb).
        # Before 15 Jan = Christmas break.
        phases={"exams": ("2024-01-15", "2024-02-16"), "lectures": ("2024-02-19", "2024-06-01")}),
    "surf": dict(
        load=load_surf, folder="data/isp/SURF", tz="Europe/Amsterdam",
        holidays=["2024-04-01"],  # Easter Monday
        phases={}),
}

for name, cfg in NETWORKS.items():
    raw, links = cfg["load"](cfg["folder"])
    empty = raw.columns[raw.isna().all()]  # no measurement at either end, ever, to drop
    raw, links = raw.drop(columns=empty), links[~links.link.isin(empty)]

    measured = raw.notna().mean(axis=1)
    raw = raw[raw.index >= measured.index[measured >= 0.5][0]]

    loads, _ = clean(raw, raw.index[int(TRAIN_FRAC * len(raw))], STEPS_PER_WEEK)

    calendar = calendar_features(loads.index, cfg["tz"], cfg["holidays"], cfg["phases"])
    od = estimate_traffic_matrix(loads, links)  # tomogravity per step, as Hypnos: tens of minutes per network
    NetworkData(loads, raw.isna(), links, calendar, od).save(f"data/isp/{name}")
