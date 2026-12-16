import json
from pathlib import Path

from stable_baselines3 import PPO

from ntf.data.dataset import NetworkData
from ntf.model.base import SleepModel
from ntf.rl.environment import LinkStates, Observation, cable_names, decode, router_graph
from ntf.simulator.simulator import make_simulator


class RLSleep(SleepModel):
    """
    A PPO policy trained by ntf.rl.train (MLP or GNN), or its behaviour-cloned start (bc_model), behind the SleepModel
    interface.

    names: the controllable cables in the policy's action order (the env's `names`, saved as names.json next to the
    policy by ntf.rl.train); bit i of the action is names[i]. The observation, forecasts included, is rebuilt whenever
    decide() gets a different NetworkData, so one controller can run on validation data and then on test data.
    forecasts: the (T, k, E) link-load forecasts the policy observes, for the data decide() gets (see Observation),
    already multiplied by the demand scale; None for a policy trained without forecasts.
    rerouted: whether the policy was trained with the rerouted utilisation in its observation; if so a simulator is
    built on the data decide() gets, to route its demand around the sleeping cables, unless `simulator` is given.
    simulator: the simulator of the data decide() gets, used for the rerouted utilisation instead of building one;
    needed for data whose `od` is empty (SWITCH and SURF loaded with ntf.rl.environment.isp_data).
    flap_window: as the env's, when the policy observed how recently each cable switched; the controller then tracks
    that itself from the sleep sets decide() gets (so call it at every step, in order).
    delays: (sleep_steps, wake_steps) of the simulator the policy was trained on, when it had delays: the policy then
    observed each cable's actual state, which the controller tracks itself with the simulator's LinkStates from the
    sleep sets decide() gets (call it at every step, in order, from the first step of the stretch); `simulator` (or
    the one built on the data) must have the same delays.
    """

    def __init__(self, policy_path, names: list[str], forecasts=None, rerouted: bool = False, flap_window: int = 0,
                 simulator=None, delays: tuple[int, int] = (0, 0)):
        super().__init__(forecasting_model=None)
        self.policy = PPO.load(str(policy_path), device='cpu')
        self.names = list(names)
        self.forecasts = forecasts
        self.rerouted = rerouted
        self.flap_window = flap_window
        self.simulator = simulator
        self.delays = tuple(delays)
        # the links' state under delays, as LinkSleepEnv.links
        self._links: LinkStates | None = None
        # sleep set at the previous call
        self._prev: set[str] | None = None
        # cable -> step it changed state, as LinkSleepEnv.last
        self._last: dict[str, int] = {}
        self._data: NetworkData | None = None
        self._observe: Observation | None = None

    @classmethod
    def from_run(cls, run_dir, model: str = 'best_model', forecasts=None, simulator=None) -> 'RLSleep':
        """
        Load `model`.zip, names.json and observation.json (absent in runs from before the rerouted utilisation,
        which did not observe it; without delays in runs from before them) from a run directory written by
        ntf.rl.train.
        """
        run_dir = Path(run_dir)
        names = json.loads((run_dir / 'names.json').read_text())
        settings = run_dir / 'observation.json'
        settings = json.loads(settings.read_text()) if settings.exists() else {}
        return cls(run_dir / f'{model}.zip', names, forecasts, settings.get('rerouted', False),
                   settings.get('flap_window', 0), simulator,
                   (settings.get('sleep_steps', 0), settings.get('wake_steps', 0)))

    def _decide(self, state: NetworkData, traffic, off: set[str]) -> set[str]:
        """
        Unused: SleepModel.decide hands _decide a (steps, N, N) traffic matrix without the step, with parallel links
        summed; the policy observes its own inputs at t (ntf.rl.environment.Observation), so decide() is overridden instead.
        """
        raise NotImplementedError("RLSleep decides in decide(state, t, off)")

    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        delayed = max(self.delays) > 0
        if state is not self._data:
            self._data, self._prev, self._last, self._links = state, None, {}, None
            sim = None
            if self.rerouted or delayed:
                sim = self.simulator or make_simulator(state, router_graph(state))
            if delayed and (sim.sleep_steps, sim.wake_steps) != self.delays:
                raise ValueError(f'the policy was trained with (sleep, wake) delays of {self.delays} steps, the '
                                 f'simulator has {(sim.sleep_steps, sim.wake_steps)}')
            self._sim = sim
            self._observe = Observation(state, self.names, forecasts=self.forecasts,
                                        simulator=sim if self.rerouted else None,
                                        flap_window=self.flap_window, delays=sim if delayed else None)
        if delayed:
            if self._links is None:  # the first step of a stretch: every link up, as LinkSleepEnv.reset
                self._links = LinkStates(self._sim, t + 1)
            else:  # `off` was asked for at t (as LinkSleepEnv.step)
                ids = {name: c for c, name in enumerate(cable_names(self._sim))}
                self._links.advance({ids[n] for n in off})
        if self._prev is not None:
            self._last.update({n: t for n in set(off) ^ self._prev})
        self._prev = set(off)
        obs = self._observe(t, off, self._last, self._links)
        action, _ = self.policy.predict(obs, deterministic=True)
        return decode(action, self.names)
