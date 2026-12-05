from typing import Any

from pandas import DataFrame, Series

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG, shadow_property

# TODO: we should verify that these objects return basic python
# objects instead of, e.g., pandas objects (#76).


@shadow_property(input_type="either")
def columns(dataset: DataFrame, context: GuaranteeCalculationContext):
    if context.target_column is not None:
        cols = [context.target_column]
    else:
        # Please don't make this a `PandasObjectProxy`, it will mess up
        # the internals of `dille` as that assumes we can just use it
        # as an iterator.
        cols = list(dataset.columns)
    return cols


@shadow_property(input_type="either")
def shape(dataset: DataFrame, series: Series | None = None):
    if series is None:
        return dataset.shape
    else:
        return series.shape


@shadow_property(input_type="either")
def row_count(dataset: DataFrame):
    # TODO: If we are using sampling, this is based on the sample, which is always lower than the actual amount (#100).
    return dataset.shape[0]


@shadow_property(input_type="either")
def column_count(dataset: DataFrame):
    return dataset.shape[1]


@shadow_property()
def dtype(series: Series):
    return series.dtype.name


@shadow_property(tags=(COLUMN_STATISTIC_TAG,))
def nunique(series: Series):
    return series.nunique()


@shadow_property(tags=(COLUMN_STATISTIC_TAG,))
def unique(series: Series):
    # A list keeps the values accessible; a numpy array would be wrapped in an `ObjectProxy` that drops its elements.
    prop = series.unique().tolist()
    return prop


@shadow_property(tags=(COLUMN_STATISTIC_TAG,))
def hasna(series: Series):
    return series.hasnans


@shadow_property(tags=(COLUMN_STATISTIC_TAG,))
def value_counts(series: Series) -> dict[Any, int]:
    # A dict of native Python values, ordered by descending count as `Series.value_counts` is.
    counts = series.value_counts()
    prop = dict(zip(counts.index.tolist(), counts.tolist()))
    return prop


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def mean(series: Series):
    return series.mean()


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def median(series: Series):
    return series.median()


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def q25(series: Series):
    return series.quantile(0.25)


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def q75(series: Series):
    return series.quantile(0.75)


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def std(series: Series):
    return series.std()


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def variance(series: Series):
    return series.var()


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def sum(series: Series):
    return series.sum()


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def min(series: Series):
    return series.min()


@shadow_property(is_numerical=True, tags=(COLUMN_STATISTIC_TAG,))
def max(series: Series):
    return series.max()
