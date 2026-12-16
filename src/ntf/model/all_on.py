from ntf.data.dataset import NetworkData
from ntf.model.base import SleepModel

class AllOn(SleepModel):
    """
    Reference controller that keeps every cable awake.
    """

    def decide(self, state: NetworkData, t: int, off: set[str]) -> set[str]:
        # without building the traffic matrix SleepModel.decide passes to _decide
        return set() 

    def _decide(self, state: NetworkData, traffic, off: set[str]) -> set[str]:
        return set()
