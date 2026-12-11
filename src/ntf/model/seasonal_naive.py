import numpy as np

from ntf.model.base import ForecastingModel


class SeasonalNaive(ForecastingModel):
    """
    Use the same value as ``period`` timesteps ago (e.g. ``period=288`` is the same time yesterday at 5 minutes).
    """

    def __init__(self, context_length: int, steps: int = 1, *, period: int):
        super().__init__(context_length, steps)
        if context_length < period:
            raise ValueError(f'context_length must be at least one period ({period} steps).')
        self.period = period

    def _train(self, train, val):
        pass

    def _predict(self, context):
        index = self.context_length - self.period + np.arange(self.steps) % self.period
        return context[:, index]
