"""
Imitation learning for the link-sleep policy: clone an expert controller (Hypnos) into the PPO policy network, which
PPO then fine-tunes to do better than the expert (ntf.rl.train).

Behaviour cloning (BC) maximises the policy's log-likelihood of the expert's action in each recorded observation.
DAgger (Ross et al., 2011) then rolls out the cloned policy, labels the states it reaches with the expert's action,
adds them to the data and clones again, so the policy also learns what to do in states the expert never visits (here:
its own sleep sets, which change the rerouted utilisation and the sleep bits it observes).

The expert is any SleepModel; for Hypnos the label depends only on the loads at t, not on the sleep set, so labelling
the learner's states costs one Hypnos call per step.
"""
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from ntf.data.dataset import NetworkData
from ntf.model.base import SleepModel
from ntf.rl.environment import LinkSleepEnv, encode


def collect(env: LinkSleepEnv, data: NetworkData, expert: SleepModel, start: int, end: int,
            learner: ActorCriticPolicy | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Observations, expert actions (bits in env.names order) and the step of each, at steps start..end-1. The expert
    acts, or, with `learner`, the learner acts (deterministically) and the expert only labels the states it reaches
    (DAgger).
    """
    obs, _ = env.reset(options={"t": start, "end": end})
    observations, actions, steps, done = [], [], [], False
    while not done:
        label = encode(expert.decide(data, env.t, env.off), env.names)
        observations.append(obs)
        actions.append(label)
        steps.append(env.t)
        act = label if learner is None else learner.predict(obs, deterministic=True)[0]
        obs, _, _, done, _ = env.step(act)
    return np.stack(observations), np.stack(actions).astype(np.float32), np.array(steps)


def bc_loss(policy: ActorCriticPolicy, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """
    Mean negative log-likelihood of `actions` under the policy (summed over the action bits).
    """
    return -policy.get_distribution(obs).log_prob(actions).mean()


def clone(policy: ActorCriticPolicy, observations: np.ndarray, actions: np.ndarray, epochs: int = 10,
          batch: int = 256, lr: float = 1e-3, seed: int = 0) -> list[float]:
    """
    Behaviour cloning: fit the policy's action distribution to the expert's actions. Uses its own Adam optimiser,
    so PPO's optimiser state is untouched. Returns the mean loss per epoch.
    """
    rng = np.random.default_rng(seed)
    optimiser = torch.optim.Adam(policy.parameters(), lr=lr)
    obs_t, act_t = torch.as_tensor(observations), torch.as_tensor(actions)
    policy.set_training_mode(True)
    losses = []
    for _ in range(epochs):
        order, total = rng.permutation(len(obs_t)), 0.0
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            loss = bc_loss(policy, obs_t[idx], act_t[idx])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss) * len(idx)
        losses.append(total / len(obs_t))
    policy.set_training_mode(False)
    return losses

