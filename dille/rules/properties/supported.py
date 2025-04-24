# """
# Stores the supported property calculations.
# """

# import numpy as np
# import pandas as pd
# import scipy
# from enum import Enum
# from collections.abc import Mapping, Callable


# class PropertyKey(Enum):
#     Min = "min"
#     Max = "max"
#     Mean = "mean"
#     Median = "median"
#     StDev = "stdev"
#     L2Norms = "l2_norms"
#     ValueCounts = "value_counts"
#     Unique = "unique"
#     HasNa = "hasna"
#     # TODO: Dimensionality is redundant and is captured by PropertyKey.Shape and PropertyKey.Columns
#     Dimensionality = "dimensionality"
#     IsSparse = "issparse"
#     IsNumeric = "isnumeric"
#     Columns = "columns"
#     Shape = "shape"


# # TODO: We need a more indirect link for these properties.
# # This will not be maintainable in the long run and quite
# # restrictive in general; rules should be able to calculate
# # arbitrary properties and cache those somehow.
# # I suggest making the DataFrame accessible in evaluator function,
# # and if caching is actually relevant, we deal with caching on a
# # use-case basis. For things like "Shape" and "Columns", it really
# # doesn't make sense.
# _SUPPORTED: Mapping[PropertyKey, Callable[[pd.DataFrame], pd.Series]] = {
#     PropertyKey.Min: lambda ds: ds.min(),
#     PropertyKey.Max: lambda ds: ds.max(),
#     PropertyKey.Mean: lambda ds: ds.mean(),
#     PropertyKey.Median: lambda ds: ds.median(),
#     PropertyKey.StDev: lambda ds: ds.std(),
#     PropertyKey.L2Norms: lambda ds: np.linalg.norm(ds, axis=0),
#     PropertyKey.ValueCounts: lambda ds: ds.value_counts(),
#     PropertyKey.Unique: lambda ds: ds.nunique(),
#     PropertyKey.HasNa: lambda ds: ds.isna().any().any(),
#     PropertyKey.Dimensionality: lambda ds: ds.shape,
#     # TODO: verify if this is the only way to identify sparse dataset.
#     PropertyKey.IsSparse: lambda ds: scipy.sparse.issparse(ds),
#     PropertyKey.IsNumeric: lambda ds: pd.Series(pd.api.types.is_numeric_dtype(ds[col]) for col in ds.columns),
#     PropertyKey.Columns: lambda ds: ds.columns,
#     PropertyKey.Shape: lambda ds: ds.shape,
# }


# def get_property(key: PropertyKey) -> pd.Series:
#     return _SUPPORTED[key]
