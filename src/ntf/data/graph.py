from dataclasses import dataclass
import numpy as np
import pandas as pd

from ntf.data.dataset import NetworkData
from ntf.data.traffic_matrix import node_order

@dataclass(frozen=True)
class Graph:
    """
    Immutable class that contains fixed facts about the network 
    that are given to the model once with the training data.
    """
    
    nodes: list[str]
    """
    A list of all nodes in the graph.
    """
    
    adjacency: np.ndarray
    """
    The adjacency matrix of the graph.
    """
    
    # steps_per_day: int
    # """
    # Used by some models that take a number of steps back.
    # """

    is_links: bool

    @property
    def link_mask(self) -> np.ndarray | None:
        """
        A mask where each link is a 1 and everything else is a 0.
        This is the same as the adjacency matrix.
        Does not exist if only OD matrix
        """
        return self.adjacency if self.is_links else None



def to_link_matrix(data: NetworkData) -> tuple[np.ndarray, Graph]:
    links = data.links

    # Nodes are the union between sources and destinations, in the same order as the traffic matrix
    nodes = node_order(links)

    index = {name: k for k, name in enumerate(nodes)}
    i, j = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()
    values = np.zeros((len(data.loads), len(nodes), len(nodes)))
    np.add.at(values, (slice(None), i, j), data.loads[links.link].to_numpy())  # parallel links are summed
    
    # Generate mask/adjacency matrix
    mask = np.zeros((len(nodes), len(nodes)), dtype=bool)
    mask[i, j] = True

    return values, Graph(nodes, mask | mask.T, True)

def to_od_matrix(data: NetworkData) -> tuple[np.ndarray, Graph]:
    """The traffic matrix `data.od` as a (T, N, N) array, with the router graph from `data.links`."""
    links = data.links
    nodes = node_order(links)
    index = {name: k for k, name in enumerate(nodes)}
    i, j = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()
    adjacency = np.zeros((len(nodes), len(nodes)), dtype=bool)
    adjacency[i, j] = True
    return data.od_matrix(nodes), Graph(nodes, adjacency | adjacency.T, False)

def from_link_matrix(forecast: np.ndarray, data: NetworkData, graph: Graph) -> pd.DataFrame:
    links = data.links
    index = {name: k for k, name in enumerate(graph.nodes)}
    i, j = links.src.map(index).to_numpy(), links.dst.map(index).to_numpy()
    share = links.capacity_gbps / links.groupby(["src", "dst"]).capacity_gbps.transform("sum")
    step = data.loads.index[1] - data.loads.index[0]
    times = pd.date_range(data.loads.index[-1] + step, periods=len(forecast), freq=step)
    return pd.DataFrame(forecast[:, i, j] * share.to_numpy(), index=times, columns=links.link)
