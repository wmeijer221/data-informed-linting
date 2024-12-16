"""
Stores the supported property calculations.
"""

import numpy as np
import pandas as pd
from enum import Enum
from collections.abc import Mapping, Callable


class PropertyKey(Enum):
    Min = "min"
    Max = "max"
    Mean = "mean"
    Median = "median"
    StDev = "stdev"
    L2Norms = "l2_norms"
    ValueCounts = "value_counts"


_SUPPORTED: Mapping[PropertyKey, Callable[[pd.DataFrame], pd.Series]] = {
    PropertyKey.Min: lambda ds: ds.min(),
    PropertyKey.Max: lambda ds: ds.max(),
    PropertyKey.Mean: lambda ds: ds.mean(),
    PropertyKey.Median: lambda ds: ds.median(),
    PropertyKey.StDev: lambda ds: ds.std(),
    PropertyKey.L2Norms: lambda ds: np.linalg.norm(ds, axis=0),
    PropertyKey.ValueCounts: lambda ds: ds.value_counts(),
}


def get_property(key: PropertyKey) -> pd.Series:
    return _SUPPORTED[key]
