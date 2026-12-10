from dataclasses import dataclass

import numpy as np
import pandas as pd

from ntf.data.traffic_matrix import od_columns


@dataclass
class NetworkData:
    loads: pd.DataFrame
    imputed: pd.DataFrame
    links: pd.DataFrame
    calendar: pd.DataFrame
    od: pd.DataFrame

    @property
    def utilisation(self):
        """Load as a share of capacity, same shape as `loads`."""
        return self.loads / self.links.set_index("link").capacity_gbps

    def od_matrix(self, nodes: list[str]) -> np.ndarray:
        """
        `od` as a (T, N, N) array with both axes in `nodes` order.
        """
        return self.od[od_columns(nodes)].to_numpy().reshape(len(self.od), len(nodes), len(nodes))

    def save(self, prefix):
        self.loads.to_parquet(f"{prefix}_loads.parquet")
        self.imputed.to_parquet(f"{prefix}_imputed.parquet")
        self.links.to_csv(f"{prefix}_links.csv", index=False)
        self.calendar.to_parquet(f"{prefix}_calendar.parquet")
        self.od.to_parquet(f"{prefix}_od.parquet")

    @classmethod
    def load(cls, prefix):
        return cls(pd.read_parquet(f"{prefix}_loads.parquet"), pd.read_parquet(f"{prefix}_imputed.parquet"),
                   pd.read_csv(f"{prefix}_links.csv"), pd.read_parquet(f"{prefix}_calendar.parquet"),
                   pd.read_parquet(f"{prefix}_od.parquet"))
