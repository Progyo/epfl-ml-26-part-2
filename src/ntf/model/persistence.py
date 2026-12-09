from ntf.model.base import ForecastingModel

import numpy as np

class Persistence(ForecastingModel):
    """
    Extremely simple model that just uses the previous timestep
    as its prediction.
    """
    def _train(self, train, val):
        pass

    def _predict(self, context):
        return np.repeat(context[:, -1:], self.steps, axis=1)