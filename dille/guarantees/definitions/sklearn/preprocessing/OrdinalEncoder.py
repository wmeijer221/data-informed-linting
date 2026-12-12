"""
Guarantees of `sklearn.preprocessing.OrdinalEncoder`. With the default `categories="auto"`, the categories of every
feature are its sorted distinct values from the fitted data, and every value is encoded as the position of its
category, so encoding is bijective and order-preserving. Missing values are encoded as `encoded_missing_value` (NaN by
default, which keeps them missing). Options that change this mapping (explicit categories, infrequent categories, and
unknown categories) are not supported.
"""

import math
from numbers import Real
from typing import Any

import astroid.nodes as nodes
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs, get_fitted_input
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict

_ENDPOINT = "sklearn.preprocessing.OrdinalEncoder"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")
_UNSUPPORTED_OPTIONS = ("min_frequency", "max_categories")


@multi_guarantee(
    guarantee_id="OE-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def ordinal_encoder_structure(context: GuaranteeCalculationContext) -> Any:
    """Every feature is encoded into one column, labelled like its input (as by `get_feature_names_out()`)."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="OE-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique", "hasna"),
)
def ordinal_encoder_value_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Every category gets its own code. Missing values are encoded as `encoded_missing_value`: by default NaN, which keeps
    them missing, and otherwise a number of their own (scikit-learn rejects a number that is also a category's code).
    """
    _require_supported_mapping(context, columns=[context.target_column])
    data = _get_input(context)
    nunique, hasna = context.state.property_resolver.get_properties(
        node=data, properties=["nunique", "hasna"], column_name=context.target_column
    )
    keeps_missing_values = _keeps_missing_values(context)
    if context.property_name == "hasna":
        prop = bool(hasna) and keeps_missing_values
        return prop
    encoded_nunique = nunique if keeps_missing_values or not hasna else nunique + 1
    return encoded_nunique


@multi_guarantee(
    guarantee_id="OE-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("spearman",),
)
def ordinal_encoder_correlation(context: GuaranteeCalculationContext) -> Any:
    """
    The codes follow the sorted order of the categories, which is the order of the values for numeric features, so the
    ranks of every feature are preserved. Correlations involve every feature, so all of them must be numeric; the
    `spearman` property ranks other values differently (e.g., numeric strings by their number). Encoding missing values
    as a number changes how they pair with other features.
    """
    data = _get_input(context)
    data_columns = context.state.property_resolver.get_property(node=data, property="columns")
    columns = list(data_columns)
    _require_supported_mapping(context, columns=columns)
    keeps_missing_values = _keeps_missing_values(context)
    for column in columns:
        dtype = context.state.property_resolver.get_property(node=data, property="dtype", column_name=column)
        is_numeric = is_numeric_dtype(str(dtype)) and not is_bool_dtype(str(dtype))
        if not is_numeric:
            raise GuaranteeNotImplementedError(
                f"OrdinalEncoder correlations require numeric features, but {column!r} has dtype {dtype}"
            )
        hasna = context.state.property_resolver.get_property(node=data, property="hasna", column_name=column)
        if hasna and not keeps_missing_values:
            raise GuaranteeNotDerivableError(
                context,
                reason=f"Encoding the missing values of {column!r} as a number changes how they pair with other columns",
            )
    prop = inherit_property(context, data_parameter="X")
    return prop


@multi_guarantee(
    guarantee_id="OE-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def ordinal_encoder_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _get_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    return data


def _keeps_missing_values(context: GuaranteeCalculationContext) -> bool:
    constructor_kwargs = get_constructor_kwargs(context)
    if constructor_kwargs.is_default_kwarg(keyword="encoded_missing_value"):
        encoded_missing_value = constructor_kwargs.get_const(keyword="encoded_missing_value")
    else:
        encoded_missing_value = resolve_static_value(
            context.state.data_tracer, node=constructor_kwargs.get_node(keyword="encoded_missing_value")
        )
    keeps_missing_values = isinstance(encoded_missing_value, Real) and math.isnan(encoded_missing_value)
    return keeps_missing_values


def _require_supported_mapping(context: GuaranteeCalculationContext, *, columns: list[Any]) -> None:
    """
    Requires the default bijective mapping: automatic categories, no infrequent categories, and (for `transform`) no
    categories that were unknown during fitting.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    try:
        categories = constructor_kwargs.get_const(keyword="categories")
    except NotImplementedError:
        # Explicit categories are a list per feature, which is not a constant.
        categories = None
    if categories != "auto":
        raise GuaranteeNotImplementedError("OrdinalEncoder guarantees only support categories='auto'")
    for option in _UNSUPPORTED_OPTIONS:
        if is_given(constructor_kwargs, keyword=option):
            raise GuaranteeNotImplementedError(f"OrdinalEncoder guarantees do not support `{option}`")
    endpoint = context.state.call_name_resolver.resolve(context.node)
    if endpoint != f"{_ENDPOINT}.transform":
        # `fit_transform` encodes the data it is fitted on, which has no unknown categories.
        return
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    data = _get_input(context)
    handle_unknown = constructor_kwargs.get_const(keyword="handle_unknown")
    for column in columns:
        fit_values = get_value_counts_dict(context, node=fit_data, column=column)
        values = get_value_counts_dict(context, node=data, column=column)
        unknown_values = [value for value in values if value not in fit_values]
        if len(unknown_values) == 0:
            continue
        if handle_unknown == "error":
            raise ValueError(f"Found unknown categories {unknown_values!r} in column {column!r} during transform")
        raise GuaranteeNotImplementedError("OrdinalEncoder guarantees do not support encoding unknown categories")
