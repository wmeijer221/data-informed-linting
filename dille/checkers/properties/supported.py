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
    Unique = "unique",
    HasNa = "hasna"
    Dimensionality = "dimensionality"


# TODO: We need a more indirect link for these properties.
# This will not be maintainable in the long run and quite
# restrictive in general; rules should be able to calculate
# arbitrary properties and cache those somehow.
_SUPPORTED: Mapping[PropertyKey, Callable[[pd.DataFrame], pd.Series]] = {
    PropertyKey.Min: lambda ds: ds.min(),
    PropertyKey.Max: lambda ds: ds.max(),
    PropertyKey.Mean: lambda ds: ds.mean(),
    PropertyKey.Median: lambda ds: ds.median(),
    PropertyKey.StDev: lambda ds: ds.std(),
    PropertyKey.L2Norms: lambda ds: np.linalg.norm(ds, axis=0),
    PropertyKey.ValueCounts: lambda ds: ds.value_counts(),
    PropertyKey.Unique: lambda ds: ds.nunique(),
    PropertyKey.HasNa: lambda ds: ds.isna().any().any(),
    PropertyKey.Dimensionality: lambda ds: ds.shape[1],
}


def get_property(key: PropertyKey) -> pd.Series:
    return _SUPPORTED[key]
