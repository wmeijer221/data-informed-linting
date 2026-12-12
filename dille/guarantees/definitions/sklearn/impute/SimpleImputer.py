"""
Guarantees of `sklearn.impute.SimpleImputer`, which replaces the missing values of every feature with a fill value that
is fitted per feature: the mean, the median, the most frequent value, or a constant.

- Features are retained one-to-one, unless features that were empty during fitting are dropped.
- No missing values remain once they are replaced by a non-missing fill value.
- The fill value is added to the `value_counts` of a feature with the number of its missing values.
- Correlations are calculated against every feature, so they are not derivable once any feature is imputed.
- The result is a NumPy array, unless `set_output` configures another container.
"""

import math
import numbers
from typing import Any

import pandas
from pandas.api.types import is_numeric_dtype, pandas_dtype

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import (
    constructor_value_is,
    get_constructor_kwargs,
    get_empty_fitted_features,
    get_fitted_input,
    get_float_output_dtype,
    transformer_output_is_nd_array,
)
from dille.guarantees.calculators.value_mapping import is_missing_value, map_value_counts
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict

_ENDPOINT = "sklearn.impute.SimpleImputer"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")
_FLOAT_STRATEGIES = ("mean", "median")
# The fill values of the constant strategy without `fill_value`, for numeric and other features.
_DEFAULT_NUMERIC_FILL_VALUE = 0
_DEFAULT_OTHER_FILL_VALUE = "missing_value"


@multi_guarantee(
    guarantee_id="SI-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("row_count",),
)
def simple_imputer_row_count(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="SI-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("hasna",),
    precondition=lambda context: _fill_value_is_not_missing(context),
)
def simple_imputer_has_no_missing_values(context: GuaranteeCalculationContext) -> bool:
    # Every missing entry of a retained feature is replaced by a non-missing statistic or fill value.
    return False


@multi_guarantee(
    guarantee_id="SI-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape"),
    precondition=lambda context: constructor_value_is(context, parameter="add_indicator", expected=False),
)
def simple_imputer_feature_structure(context: GuaranteeCalculationContext) -> Any:
    """Features are retained one-to-one unless features that were empty during fitting are dropped."""
    if _may_drop_empty_features(context) and _has_empty_fitted_feature(context):
        # TODO: Raise `GuaranteeNotImplementedError` instead, or a `ValueError` if this case should not be supported (#99).
        raise NotImplementedError("SimpleImputer drops features that are empty during fitting")
    structure = inherit_property(context, data_parameter="X")
    return structure


@multi_guarantee(
    guarantee_id="SI-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
    precondition=lambda context: _uses_float_strategy(context),
)
def simple_imputer_dtype(context: GuaranteeCalculationContext) -> str:
    return get_float_output_dtype(context, data_parameter="X")


@multi_non_derivable_guarantee(
    guarantee_id="SI-0005",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("pearson", "spearman", "kendall"),
    precondition=lambda context: _imputes_missing_values(context),
    reason="Imputing missing values changes how values are paired across features, which depends on the joint distribution",
)
def simple_imputer_correlation_with_missing_values() -> None:
    """Correlations are calculated against every feature, so imputing any feature affects all of them."""


def _imputes_missing_values(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the transformed input contains missing values that are replaced by a non-missing value."""
    constructor_kwargs = get_constructor_kwargs(context)
    if not _argument_is_nan_or_na(kwargs=constructor_kwargs, keyword="missing_values"):
        # Other placeholders (e.g., `-1`) mark entries that the `hasna` property does not detect.
        return False
    if not _fill_value_is_not_missing(context):
        # Missing values are replaced by missing values, which leaves the value pairings unchanged.
        return False
    imputes_missing_values = any_column_has_missing_values(context, data_parameter="X")
    return imputes_missing_values


def _fill_value_is_not_missing(context: GuaranteeCalculationContext) -> bool:
    if not constructor_value_is(context, parameter="strategy", expected="constant"):
        # Learned statistics ignore missing values; empty features are dropped or filled with zero.
        return True
    kwargs = get_constructor_kwargs(context)
    is_missing = _argument_is_nan_or_na(kwargs=kwargs, keyword="fill_value")
    is_not_missing = not is_missing
    return is_not_missing


def _argument_is_nan_or_na(kwargs: EnrichedKwargs, *, keyword: str) -> bool:
    """
    Tests whether an argument is a scalar NaN or `pandas.NA`. These are the placeholders that mark the same entries
    as missing as the `hasna` property does (scikit-learn treats them alike as well). Only defaults and constant
    literals are resolved; other explicit arguments (e.g., `numpy.nan` or `-1`) raise an exception.
    """
    value = kwargs.get_const(keyword=keyword)
    is_nan = isinstance(value, numbers.Real) and math.isnan(value)
    is_nan_or_na = is_nan or value is pandas.NA
    return is_nan_or_na


def _uses_float_strategy(context: GuaranteeCalculationContext) -> bool:
    constructor_kwargs = get_constructor_kwargs(context)
    strategy = constructor_kwargs.get_const(keyword="strategy")
    uses_float_strategy = strategy in _FLOAT_STRATEGIES
    return uses_float_strategy


def _may_drop_empty_features(context: GuaranteeCalculationContext) -> bool:
    keeps_empty_features = constructor_value_is(context, parameter="keep_empty_features", expected=True)
    uses_constant_strategy = constructor_value_is(context, parameter="strategy", expected="constant")
    may_drop = not keeps_empty_features and not uses_constant_strategy
    return may_drop


def _has_empty_fitted_feature(context: GuaranteeCalculationContext) -> bool:
    empty_features = get_empty_fitted_features(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    has_empty_feature = len(empty_features) > 0
    return has_empty_feature


@multi_guarantee(
    guarantee_id="SI-0006",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def simple_imputer_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="SI-0007",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique", "value_counts"),
)
def simple_imputer_value_counts(context: GuaranteeCalculationContext) -> Any:
    """
    Every missing value of a feature becomes its fill value: the mean, median, or most frequent value of the fitted
    feature, or the constant `fill_value`. The fill value is added to `value_counts` with the number of missing values
    (`row_count - sum(value_counts)`), merged with its existing count if the feature already contains it.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    if not _argument_is_nan_or_na(kwargs=constructor_kwargs, keyword="missing_values"):
        raise GuaranteeNotImplementedError("SimpleImputer value statistics require NaN as missing_values")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X")
    fill_value = _get_fill_value(context)
    mapped = map_value_counts(
        context,
        node=data,
        column=context.target_column,
        function=lambda value: fill_value if is_missing_value(value) else value,
        maps_missing_values=True,
    )
    prop = mapped.get_property(context.property_name)
    return prop


@multi_guarantee(
    guarantee_id="SI-0008",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def simple_imputer_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _get_fill_value(context: GuaranteeCalculationContext) -> Any:
    """Calculates the value that replaces the missing values of the target feature, as fitted by scikit-learn."""
    constructor_kwargs = get_constructor_kwargs(context)
    strategy = constructor_kwargs.get_const(keyword="strategy")
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    fit_nunique = context.state.property_resolver.get_property(
        node=fit_data, property="nunique", column_name=context.target_column
    )
    is_empty_feature = fit_nunique == 0 and strategy != "constant"
    if is_empty_feature:
        if not constructor_value_is(context, parameter="keep_empty_features", expected=True):
            raise KeyError(f"SimpleImputer drops the feature {context.target_column!r}, which is empty during fitting")
        # Empty features that are kept are filled with zeros.
        return 0
    match strategy:
        case "mean" | "median":
            fill_value = context.state.property_resolver.get_property(
                node=fit_data, property=strategy, column_name=context.target_column
            )
        case "most_frequent":
            value_counts = get_value_counts_dict(context, node=fit_data, column=context.target_column)
            most_frequent_count = max(value_counts.values())
            # scikit-learn breaks ties by taking the smallest of the most frequent values.
            fill_value = min(value for value, count in value_counts.items() if count == most_frequent_count)
        case "constant":
            fill_value = _get_constant_fill_value(context, fit_data=fit_data)
        case _:
            raise ValueError(f"SimpleImputer value statistics do not support strategy {strategy!r}")
    return fill_value


def _get_constant_fill_value(context: GuaranteeCalculationContext, *, fit_data: Any) -> Any:
    constructor_kwargs = get_constructor_kwargs(context)
    fill_value = constructor_kwargs.get_const(keyword="fill_value")
    if fill_value is not None:
        return fill_value
    dtype = context.state.property_resolver.get_property(node=fit_data, property="dtype", column_name=context.target_column)
    is_numeric = is_numeric_dtype(pandas_dtype(dtype))
    default_fill_value = _DEFAULT_NUMERIC_FILL_VALUE if is_numeric else _DEFAULT_OTHER_FILL_VALUE
    return default_fill_value
