from dataclasses import dataclass

import pandas as pd


@dataclass
class NetworkData:
    loads: pd.DataFrame
    imputed: pd.DataFrame
    links: pd.DataFrame
    calendar: pd.DataFrame

    @property
    def utilisation(self):
        """Load as a share of capacity, same"""
        return self.loads / self.links.set_index("link").capacity_gbps

    def save(self, prefix):
        self.loads.to_parquet(f"{prefix}_loads.parquet")
        self.imputed.to_parquet(f"{prefix}_imputed.parquet")
        self.links.to_csv(f"{prefix}_links.csv", index=False)
        self.calendar.to_parquet(f"{prefix}_calendar.parquet")

    @classmethod
    def load(cls, prefix):
        return cls(pd.read_parquet(f"{prefix}_loads.parquet"), pd.read_parquet(f"{prefix}_imputed.parquet"),
                   pd.read_csv(f"{prefix}_links.csv"), pd.read_parquet(f"{prefix}_calendar.parquet"))
