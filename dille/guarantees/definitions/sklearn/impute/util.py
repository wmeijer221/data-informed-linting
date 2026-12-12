"""Helpers shared by the guarantees of the multivariate imputers `KNNImputer` and `IterativeImputer`."""

import math
import numbers
from typing import Any

import pandas

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import any_column_has_missing_values, inherit_property
from dille.guarantees.calculators.sklearn_util import constructor_value_is, get_constructor_kwargs, get_empty_fitted_features
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

IMPUTER_STRUCTURE_PROPERTIES = ("columns", "column_count", "row_count", "shape")


def calculate_imputer_structure(context: GuaranteeCalculationContext, *, estimator_endpoint: str) -> Any:
    """
    Features are retained one-to-one, except that features without any value in the fitted data are dropped unless
    `keep_empty_features=True`. The missing-value indicators of `add_indicator` are not
    supported.
    """
    if not constructor_value_is(context, parameter="add_indicator", expected=False):
        raise GuaranteeNotImplementedError("Imputer guarantees do not support `add_indicator`")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X")
    input_columns = context.state.property_resolver.get_property(node=data, property="columns")
    columns = list(input_columns)
    keeps_empty_features = constructor_value_is(context, parameter="keep_empty_features", expected=True)
    if not keeps_empty_features:
        empty_features = get_empty_fitted_features(context, estimator_endpoint=estimator_endpoint, data_parameter="X")
        columns = [column for position, column in enumerate(columns) if position not in empty_features]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, len(columns)) if context.target_column is None else (row_count,)
    return shape


def inherit_unimputed_property(context: GuaranteeCalculationContext) -> Any:
    """Columns that are not imputed keep their values, as long as missing values are marked by NaN."""
    _require_nan_placeholder(context)
    prop = inherit_property(context, data_parameter="X")
    return prop


def target_column_has_missing_values(context: GuaranteeCalculationContext) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X")
    hasna = context.state.property_resolver.get_property(node=data, property="hasna", column_name=context.target_column)
    has_missing_values = bool(hasna)
    return has_missing_values


def input_has_missing_values(context: GuaranteeCalculationContext) -> bool:
    has_missing_values = any_column_has_missing_values(context, data_parameter="X")
    return has_missing_values


def _require_nan_placeholder(context: GuaranteeCalculationContext) -> None:
    """Other placeholders (e.g., `-1`) mark entries that the `hasna` property does not detect."""
    constructor_kwargs = get_constructor_kwargs(context)
    missing_values = constructor_kwargs.get_const(keyword="missing_values")
    is_nan = isinstance(missing_values, numbers.Real) and math.isnan(missing_values)
    if not is_nan and missing_values is not pandas.NA:
        raise GuaranteeNotImplementedError(f"Imputer guarantees require NaN as missing_values, received {missing_values!r}")
