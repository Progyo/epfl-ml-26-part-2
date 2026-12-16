"""
Run any sleep controller over a fixed stretch of data through LinkSleepEnv, so every controller is scored by the
same simulator, repair and reward.
"""
import numpy as np

from ntf.data.dataset import NetworkData
from ntf.model.base import SleepModel
from ntf.rl.environment import LinkSleepEnv, encode


def rollout(model: SleepModel, data: NetworkData, env: LinkSleepEnv, start: int, end: int) -> dict:
    """
    Run a fixed sleep model from start to end in the LinkSleepEnv and return aggregate statistics from the rollout.
    """
    env.reset(options={'t': start, 'end': end})
    rows, done = [], False
    while not done:
        off = model.decide(data, env.t, env.off)
        _, reward, _, done, info = env.step(encode(off, env.names))
        rows.append(info | {'reward': reward})
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    return {'steps': len(rows),
            'asleep_share': float(col['asleep'].mean() / len(env.sim.cables)),
            'lost_pct': float(100 * col['lost_bps'].sum() / max(col['demand_bps'].sum(), 1e-12)),
            'steps_with_loss': int((col['lost_bps'] > 0).sum()),
            'max_util': float(col['max_util'].max()),
            'switches': int(col['switched'].sum()),
            'flaps': int(col['flapped'].sum()),
            'woken': int(col['woken'].sum()),
            'reward': float(col['reward'].mean())}
