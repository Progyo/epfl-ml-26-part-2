"""
Hypnos, and Hypnos deciding from what comes instead of from the loads at t, on the SWITCH sweep's test span (4-13 Mar
2024) at one demand scale and one sleep / wake delay (ntf.jobs lists every setting of the sweep).

    python -m ntf.evaluation.hypnos --scale 2 --sleep-minutes 10 --wake-minutes 60 --out x2-d10-60.json

Controllers (ntf.model.hypnos):
  Hypnos                          as published: the link loads at t
  Hypnos, perfect next step       the loads that actually come at t+1, the step the decision is for
  Hypnos, perfect lookahead       per link the most over t+1 .. t+1+wake delay, until a cable woken now would be back
                                  (only with a wake delay; without one it is the next step)
  Hypnos, <source> forecasts      the forecasts the RL policy sees (ntf.rl.forecasts: Chronos-2 q0.9 and q0.5, and
                                  the oracle file of what actually happened), per link the most of the rows that cover
                                  the coming wake delay (ntf.model.hypnos.rows_for)
The oracle file against perfect lookahead is the cost of the forecast layout; Chronos against the oracle file is the
cost of forecast error. The environment is built as ntf.rl.train builds it for a sweep run (same scale, delays, reward
and test span), so the Hypnos row matches the "Hypnos" entries of the runs' test.json.

Writes a JSON list, one entry per controller: the setting, the controller, its window or forecast rows, and its
scores (ntf.evaluation.rollout).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ntf.data.dataset import NetworkData
from ntf.evaluation.rollout import rollout
from ntf.jobs import RL_DATES
from ntf.model.hypnos import Hypnos, HypnosForecast, HypnosOracle, rows_for
from ntf.rl.environment import EnvConfig, LinkSleepEnv, build, isp_data
from ntf.rl.forecasts import ORACLE, chronos_file, load_forecasts
from ntf.simulator import simulator

ROOT = Path(__file__).resolve().parents[3]
SOURCES = {"oracle": [ORACLE], "Chronos q0.9": [chronos_file(r, 0.9) for r in ("5min", "1h", "1d")],
           "Chronos q0.5": [chronos_file(r, 0.5) for r in ("5min", "1h", "1d")]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--sleep-minutes", type=int, required=True)
    p.add_argument("--wake-minutes", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    simulator.CACHE_BYTES = 256 * 2 ** 20  # as the sweep's --route-cache-mb 256

    base, od_bps = isp_data(str(ROOT / "data/isp/switch"))
    data = NetworkData(base.loads * a.scale, base.imputed, base.links, base.calendar, base.od * a.scale)
    sim, observe = build(data, flap_window=12, od_bps=od_bps, scale=a.scale, sleep_minutes=a.sleep_minutes,
                         wake_minutes=a.wake_minutes)
    T = len(observe)
    test_start = int(data.loads.index.searchsorted(pd.Timestamp(RL_DATES[2], tz="UTC")))
    env = LinkSleepEnv(sim, observe, (observe.first, test_start), EnvConfig(lam=1000, extra_loss=True, flap=12))
    controllers = {"Hypnos": (Hypnos(sim, observe.names), {"window": 0}),
                   "Hypnos, perfect next step": (HypnosOracle(sim, observe.names, 1), {"window": 1})}
    if sim.wake_steps > 0:
        window = 1 + sim.wake_steps
        controllers["Hypnos, perfect lookahead"] = (HypnosOracle(sim, observe.names, window), {"window": window})
    used = rows_for(sim.wake_steps)
    for source, files in SOURCES.items():
        forecasts = load_forecasts(files, a.scale)
        controllers[f"Hypnos, {source} forecasts"] = (HypnosForecast(sim, observe.names, forecasts, used),
                                                      {"forecast_rows": "+".join(map(str, used))})
    rows = []
    for name, (controller, about) in controllers.items():
        start = time.time()
        result = rollout(controller, data, env, test_start, T - 1)
        rows.append({"scale": a.scale, "sleep_min": a.sleep_minutes, "wake_min": a.wake_minutes, "controller": name}
                    | about | result)
        print(f"x{a.scale:g} d{a.sleep_minutes}-{a.wake_minutes} {name}: asleep {result['asleep_share']:.4f}, "
              f"lost {result['lost_pct']:.3f}%, steps with loss {result['steps_with_loss']} "
              f"({time.time() - start:.0f} s)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=1, default=lambda v: v.item() if isinstance(v, np.generic) else str(v)))
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
