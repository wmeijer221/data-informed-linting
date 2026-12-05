"""
Indicator calculus shared by the encoders that create one binary indicator column per category (e.g., `get_dummies`,
`OneHotEncoder`, `LabelBinarizer`). Each encoder supplies its own layout of `IndicatorColumn`s; the properties of an
indicator only depend on how often it is set, and the correlations of mutually exclusive indicators follow from those
counts as well.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import astroid.nodes as nodes
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict

# The properties of a single column that `calculate_indicator_property` calculates.
INDICATOR_PROPERTIES = (
    "hasna",
    "dtype",
    "min",
    "max",
    "nunique",
    "mean",
    "variance",
    "std",
    "l2_norm",
    "value_counts",
)


@dataclass(frozen=True)
class IndicatorColumn:
    """
    A column of an encoder's result. It is either an unchanged input column (`passthrough`), or an `indicator` that is
    set for the rows in which its `source` column holds one of `values`, or is missing (`includes_missing`). Encoders
    that merge rare categories into one indicator list several values.
    """

    name: Any
    source: Any
    kind: Literal["passthrough", "indicator"]
    values: tuple[Any, ...] = field(default_factory=tuple)
    includes_missing: bool = False


def get_indicator_column(layout: Sequence[IndicatorColumn], *, name: Any) -> IndicatorColumn:
    """Returns the column of a layout with the given name, raising a `KeyError` like pandas does when it is absent."""
    matches = [column for column in layout if column.name == name]
    if len(matches) == 0:
        raise KeyError(f"Column {name!r} is not part of the result")
    indicator = matches[0]
    return indicator


def count_indicator(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, indicator: IndicatorColumn, row_count: int
) -> int:
    """Counts the rows of `data` in which an indicator column is set."""
    value_counts = get_value_counts_dict(context, node=data, column=indicator.source)
    indicator_count = sum(value_counts.get(value, 0) for value in indicator.values)
    if indicator.includes_missing:
        missing_count = row_count - sum(value_counts.values())
        indicator_count += missing_count
    return indicator_count


def calculate_indicator_property(
    context: GuaranteeCalculationContext, *, indicator_count: int, row_count: int, dtype: str
) -> Any:
    """Calculates a property of a binary column of `dtype` with `indicator_count` set values out of `row_count` rows."""
    if row_count == 0:
        raise GuaranteeNotImplementedError("The statistics of an empty indicator column are undefined")
    numpy_dtype = numpy.dtype(dtype)
    match context.property_name:
        case "hasna":
            # Indicators are set for every row, including rows with a missing source value.
            return False
        case "dtype":
            prop = numpy_dtype.name
        case "min":
            minimum = 0 if indicator_count < row_count else 1
            prop = numpy_dtype.type(minimum)
        case "max":
            maximum = 1 if indicator_count > 0 else 0
            prop = numpy_dtype.type(maximum)
        case "nunique":
            prop = indicator_nunique(indicator_count, row_count)
        case "mean":
            prop = indicator_count / row_count
        case "variance":
            prop = _indicator_variance(indicator_count, row_count)
        case "std":
            variance = _indicator_variance(indicator_count, row_count)
            prop = math.sqrt(variance)
        case "l2_norm":
            prop = math.sqrt(indicator_count)
        case "value_counts":
            prop = _indicator_value_counts(numpy_dtype, indicator_count=indicator_count, row_count=row_count)
        case _:
            raise ValueError(f"The indicator calculus does not apply to property {context.property_name!r}")
    return prop


def indicator_nunique(indicator_count: int, row_count: int) -> int:
    """An indicator holds two distinct values, unless it is set for none or for all rows."""
    nunique = 2 if 0 < indicator_count < row_count else 1
    return nunique


def calculate_indicator_correlations(indicator_counts: dict[Any, int], *, target: Any, row_count: int) -> dict[Any, float]:
    """
    Calculates the correlations of the indicator `target` against every indicator in `indicator_counts`, which must be
    mutually exclusive (e.g., the indicators of one source column). Rows in which no indicator is set (e.g., unknown
    categories) do not violate this assumption. For binary columns, Pearson, Spearman, and Kendall coincide.
    """
    target_count = indicator_counts[target]
    correlation = dict()
    for name, other_count in indicator_counts.items():
        is_same_indicator = name == target
        correlation[name] = indicator_correlation(target_count, other_count, row_count, is_same_indicator=is_same_indicator)
    return correlation


def indicator_correlation(target_count: int, other_count: int, row_count: int, *, is_same_indicator: bool) -> float:
    """Correlation of two mutually exclusive indicators, which is undefined when either one is constant."""
    if target_count in (0, row_count) or other_count in (0, row_count):
        # A constant column has no variance, so its correlation is undefined.
        return math.nan
    if is_same_indicator:
        # A non-constant column is perfectly correlated with itself.
        return 1.0
    correlation = -(target_count * other_count) / math.sqrt(
        target_count * (row_count - target_count) * other_count * (row_count - other_count)
    )
    return correlation


def _indicator_variance(indicator_count: int, row_count: int) -> float:
    if row_count < 2:
        # pandas uses `ddof=1`, which leaves the variance of a single value undefined.
        return math.nan
    variance = indicator_count * (row_count - indicator_count) / (row_count * (row_count - 1))
    return variance


def _indicator_value_counts(numpy_dtype: numpy.dtype, *, indicator_count: int, row_count: int) -> dict[Any, int]:
    """
    Counts the set and unset values of an indicator as Python scalars of its dtype (e.g., `True`, `1`, or `1.0`),
    omitting zero counts and ordered by descending count, like `Series.value_counts`. When both counts are equal, pandas
    orders them by first occurrence, which is not tracked; the mapping itself is exact.
    """
    set_scalar = numpy_dtype.type(1)
    unset_scalar = numpy_dtype.type(0)
    set_value = set_scalar.item()
    unset_value = unset_scalar.item()
    counts = [(set_value, indicator_count), (unset_value, row_count - indicator_count)]
    sorted_counts = sorted(counts, key=lambda item: item[1], reverse=True)
    value_counts = {value: count for value, count in sorted_counts if count > 0}
    return value_counts
