"""
Guarantees of `sklearn.preprocessing.RobustScaler`, which centers every feature on its median and scales it by its
interquartile range (both fitted per feature).

- Every feature is scaled on its own, so the structure and missing values are kept.
- A positive affine transformation preserves the order and the distinct values, so statistics that are invariant to it
  (e.g., `nunique` and correlations) are kept, and `value_counts` keeps its counts under transformed keys.
- Affine statistics (e.g., the mean) follow from the fitted center and scale.
- The result is a NumPy array, unless `set_output` configures another container.
"""

from numbers import Number
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import (
    constructor_value_is,
    get_constructor_kwargs,
    get_fitted_input,
    get_float_output_dtype,
    transformer_output_is_nd_array,
)
from dille.guarantees.calculators.value_mapping import map_value_counts
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.preprocessing.RobustScaler"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")

# The fitted center and scale equal the shadow `median`, `q25`, and `q75` properties only
# for the default quantile range, as both use linearly interpolated percentiles.
_DEFAULT_QUANTILE_RANGE = (25.0, 75.0)

# Statistics `s` for which `z = (x - c) / s` yields `(s - c) / s`.
_LOCATION_PROPERTIES = ("mean", "median", "q25", "q75", "min", "max")
# Statistics `s` for which `z = (x - c) / s` yields `s / s**exponent`.
_SPREAD_PROPERTY_EXPONENTS = (("std", 1), ("variance", 2))


@multi_guarantee(
    guarantee_id="RS-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape", "row_count", "hasna", "nunique"),
)
def robust_scaler_inherited_structure(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="RS-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("pearson", "spearman", "kendall", "skew", "kurtosis", "max_z_score", "max_mad_score"),
)
def robust_scaler_positive_affine_invariants(context: GuaranteeCalculationContext) -> Any:
    """Every feature is shifted and multiplied by a positive constant, which leaves these statistics unchanged."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="RS-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def robust_scaler_dtype(context: GuaranteeCalculationContext) -> str:
    return get_float_output_dtype(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="RS-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=(*_LOCATION_PROPERTIES, *(name for name, _ in _SPREAD_PROPERTY_EXPONENTS)),
    precondition=lambda context: _uses_default_scale_definition(context),
)
def robust_scaler_affine_statistics(context: GuaranteeCalculationContext) -> Number:
    """`z = (x - c) / s`, where `c` is the fitted median and `s` the fitted interquartile range."""
    center, scale = _fitted_center_and_scale(context)
    transform_value = inherit_property(context, data_parameter="X")
    spread_exponents = dict(_SPREAD_PROPERTY_EXPONENTS)
    if context.property_name in spread_exponents:
        scaled_value = transform_value / scale ** spread_exponents[context.property_name]
    else:
        scaled_value = (transform_value - center) / scale
    return scaled_value


@multi_guarantee(
    guarantee_id="RS-0006",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("value_counts",),
    precondition=lambda context: _uses_default_scale_definition(context),
)
def robust_scaler_value_counts(context: GuaranteeCalculationContext) -> dict[Any, int]:
    """
    Maps every distinct value through `z = (x - c) / s` with the fitted median `c` and interquartile range `s`, in the
    same order of floating-point operations as scikit-learn. Missing values remain missing.
    """
    center, scale = _fitted_center_and_scale(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get(keyword="X", obj_type=nodes.NodeNG)
    mapped = map_value_counts(
        context,
        node=data,
        column=context.target_column,
        function=lambda value: (float(value) - center) / scale,
        maps_missing_values=False,
    )
    value_counts = mapped.get_property("value_counts")
    return value_counts


def _uses_default_scale_definition(context: GuaranteeCalculationContext) -> bool:
    has_default_range = constructor_value_is(context, parameter="quantile_range", expected=_DEFAULT_QUANTILE_RANGE)
    has_no_unit_variance = constructor_value_is(context, parameter="unit_variance", expected=False)
    uses_default = has_default_range and has_no_unit_variance
    return uses_default


def _fitted_center_and_scale(context: GuaranteeCalculationContext) -> tuple[float, float]:
    constructor_kwargs = get_constructor_kwargs(context)
    with_centering = constructor_kwargs.get_const(keyword="with_centering")
    with_scaling = constructor_kwargs.get_const(keyword="with_scaling")
    if not isinstance(with_centering, bool) or not isinstance(with_scaling, bool):
        # `get_const` raises for arguments that are not constants, and scikit-learn's parameter validation rejects
        # constants that are not booleans.
        raise ValueError(
            f"RobustScaler requires boolean with_centering and with_scaling arguments, received {with_centering=!r} and "
            f"{with_scaling=!r}"
        )
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    fit_median, fit_q25, fit_q75 = context.state.property_resolver.get_properties(
        node=fit_data, properties=["median", "q25", "q75"], column_name=context.target_column
    )
    center = fit_median if with_centering else 0.0
    interquartile_range = fit_q75 - fit_q25
    # sklearn replaces a zero scale by one, leaving constant features unscaled.
    scale = interquartile_range if with_scaling and interquartile_range != 0 else 1.0
    return center, scale


@multi_guarantee(
    guarantee_id="RS-0005",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def robust_scaler_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="RS-0007",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def robust_scaler_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property
