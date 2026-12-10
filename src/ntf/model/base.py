from abc import ABC, abstractmethod
from ntf.data.dataset import NetworkData
import numpy as np

from ntf.data.graph import Graph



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

    @abstractmethod
    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        """
        Return all the links that should sleep in the next step.
        """
        pass


    def has_forecasting(self) -> bool:
        """
        Returns true if the model uses a forecasting model.
        """
        return self.forecasting_model is not None