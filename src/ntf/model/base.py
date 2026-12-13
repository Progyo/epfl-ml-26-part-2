from abc import ABC, abstractmethod
from dataclasses import replace
from ntf.data.dataset import NetworkData
import numpy as np

from ntf.data.graph import Graph, to_link_matrix, to_od_matrix



class ForecastingModel(ABC):
    """
    The base class for all forecasting models.
    """

    def __init__(self, context_length: int, steps: int = 1):
        super().__init__()
        self.steps = steps
        """
        The number of steps the model predicts.
        """

        self.context_length = context_length
        """
        The context length of the model. What exactly this means is
        defined by the granularity of each time step in the training data.
        """

        self.graph : Graph | None = None

    @abstractmethod
    def _predict(self, context: np.ndarray) -> np.ndarray:
        # Should support batches
        pass

    def predict(self, context: np.ndarray) -> np.ndarray:
        """
        Predict the next network state(s). This is used to feed
        the link sleep model.
        """

        if context.shape[1] < self.context_length:
            raise ValueError(f"Need {self.context_length} steps of context, got {context.shape[1]}.")

        if self.graph is None:
            raise ValueError('Graph has not been set but trying to predict!')

        forecast = self._predict(context[:, -self.context_length:])
        
        # Apply the mask if it exists
        return forecast if self.graph.link_mask is None else forecast * self.graph.link_mask

    @abstractmethod
    def _train(self, train: np.ndarray, val: np.ndarray) -> None:        
        pass

    
    def train(self, train: np.ndarray, val: np.ndarray, graph: Graph) -> None:
        """
        Train the model on the network data.
        """

        for split in (train, val):
            if len(split) < self.context_length + self.steps:
                raise ValueError("Split is shorter than one window (context_length + steps).")

        n = len(graph.nodes)
        for split in (train, val):
            if split.ndim != 3 or split.shape[1:] != (n, n):
                raise ValueError(f"Expected (T, {n}, {n}), got {split.shape}.")
        
        self.graph = graph
        self._train(train, val)



class SleepModel(ABC):
    """
    The base class for all sleep models.
    """

    def __init__(self, forecasting_model: ForecastingModel | None = None):
        super().__init__()
        self.forecasting_model : ForecastingModel|None = forecasting_model

    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        """
        Return all the links that should sleep in the next step. Steps up to and including t are known.
        """
        return self._decide(state, self.expected_traffic(state, t), off)

    @abstractmethod
    def _decide(self, state: NetworkData, traffic: np.ndarray, off: set[str]) -> set[str]:
        """
        The sleep decision from `traffic`, a (steps, N, N) array from expected_traffic().
        """
        pass

    def expected_traffic(self, state: NetworkData, t: int) -> np.ndarray:
        """
        The traffic the decision is based on, as (steps, N, N):
        without a forecasting model the link loads at step t (what Hypnos does),
        with one its forecast for steps t+1 ... t+steps, in its own format (link loads or OD matrix).
        """
        if not self.has_forecasting():
            values, _ = to_link_matrix(replace(state, loads=state.loads.iloc[t:t + 1], od=state.od.iloc[t:t + 1]))
            return values

        model = self.forecasting_model
        start = t + 1 - model.context_length
        if start < 0:
            raise ValueError(f"Need {model.context_length} steps of context, only {t + 1} up to step {t}.")
        window = replace(state, loads=state.loads.iloc[start:t + 1], od=state.od.iloc[start:t + 1])
        values, _ = to_link_matrix(window) if model.graph.is_links else to_od_matrix(window)
        return model.predict(values[None])[0]


    def has_forecasting(self) -> bool:
        """
        Returns true if the model uses a forecasting model.
        """
        return self.forecasting_model is not None