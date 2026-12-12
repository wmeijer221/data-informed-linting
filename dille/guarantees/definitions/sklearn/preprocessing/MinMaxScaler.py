"""
Guarantees of `sklearn.preprocessing.MinMaxScaler`, which maps every feature to `feature_range` with a positive affine
transformation that is fitted per feature.

- Every feature is scaled on its own, so the structure and missing values are kept.
- A positive affine transformation preserves the order of the values, so the distinct values and correlations are
  kept, unless `clip=True` clips values of `transform`'s input that lie outside the fitted range.
- Point statistics (e.g., the mean) and the L2 norm follow from the fitted minimum and maximum.
- `inverse_transform` applies the inverse transformation and never clips.
- The result is a NumPy array, unless `set_output` configures another container.
"""

from numbers import Number
from typing import Any

import astroid.nodes as nodes
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, INDEX_PROPERTIES, NoIndex
from dille.guarantees.calculators.sklearn_util import constructor_value_is, get_fitted_input, transformer_output_is_nd_array
from dille.guarantees.calculators.util import get_target_from_previous_or_self
from dille.guarantees.decorators import guarantee, multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.preprocessing.MinMaxScaler"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")


@multi_guarantee(
    guarantee_id="MMS-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def minmax_scaler_dtype(context: GuaranteeCalculationContext) -> str:
    return "float64"


@multi_guarantee(
    guarantee_id="MMS-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "shape", "row_count", "hasna"),
)
def minmax_scaler_inherited_structure(context: GuaranteeCalculationContext):
    """Every feature is scaled on its own, and missing values are kept."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="MMS-0009",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: not _clips_values(context),
)
def minmax_scaler_order_invariants(context: GuaranteeCalculationContext) -> Any:
    """
    Every feature is mapped by a positive affine function (sklearn requires `feature_range` to be increasing), which
    keeps distinct values distinct and preserves their ranks.
    """
    return inherit_property(context, data_parameter="X")


@multi_non_derivable_guarantee(
    guarantee_id="MMS-0010",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: _clips_values(context),
    reason="With `clip=True`, values outside the fitted range are clipped to the bounds of `feature_range`, which merges "
    "them; how the merged values pair with other columns depends on the joint distribution",
)
def minmax_scaler_clipped_order_statistics() -> None:
    """Clipping only applies when `transform` receives values outside the range of the fitted data."""


@multi_guarantee(
    guarantee_id="MMS-0011",
    api_endpoints=(f"{_ENDPOINT}.inverse_transform",),
    applies_to=("columns", "column_count", "shape", "row_count", "nunique", "hasna", "spearman"),
)
def minmax_scaler_inverse_transform(context: GuaranteeCalculationContext) -> Any:
    """
    `inverse_transform` applies the inverse positive affine map per feature and never clips, so the structure, missingness,
    distinct values, and ranks are unchanged.
    """
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="MMS-0004",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("mean", "min", "max", "std", "variance"),
)
def minmax_scaler_transform_point_statistic(context: GuaranteeCalculationContext) -> float:
    return _point_is_minmax_transform(context, target="X", previous_target="X", from_previous=_TRANSFORM_PREVIOUS)


@guarantee(
    guarantee_id="MMS-0005",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("l2_norm",),
)
def minmax_scaler_transform_l2_norm(context: GuaranteeCalculationContext) -> Number:
    return _l2_minmax_transform(context, target="X", previous_target="X", from_previous=_TRANSFORM_PREVIOUS)


@guarantee(
    guarantee_id="MMS-0006",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("mean", "min", "max", "std", "variance"),
)
def minmax_scaler_fit_transform_point_statistic(context: GuaranteeCalculationContext) -> float:
    return _point_is_minmax_transform(context, target="X")


@guarantee(
    guarantee_id="MMS-0007",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("l2_norm",),
)
def minmax_scaler_fit_transform_l2_norm(context: GuaranteeCalculationContext) -> Number:
    return _l2_minmax_transform(context, target="X")


def _feature_range(context: GuaranteeCalculationContext) -> tuple[int, int]:
    if not isinstance(context.node, nodes.Call):
        return 0, 1
    constructor = context.state.call_tracer.get_constructor_of(context.node)
    if not isinstance(constructor, nodes.Call):
        return 0, 1
    kwargs = context.state.node_kwarg_resolver.get(constructor)
    return kwargs.get_const(keyword="feature_range")


_TRANSFORM_PREVIOUS = (f"{_ENDPOINT}.fit", f"{_ENDPOINT}.fit_transform")


def _point_is_minmax_transform(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> float:
    fit_data = get_target_from_previous_or_self(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transformed = kwargs.get_node(keyword=target)
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transformed, nodes.NodeNG):
        raise TypeError("MinMaxScaler inputs must resolve to AST nodes")
    fit_min = context.state.property_resolver.get_property(node=fit_data, property="min", column_name=context.target_column)
    fit_max = context.state.property_resolver.get_property(node=fit_data, property="max", column_name=context.target_column)
    delta = fit_max - fit_min
    if delta != 0:
        transformed_value = context.state.property_resolver.get_property(
            node=transformed, property=context.property_name, column_name=context.target_column
        )
        scaled = (transformed_value - fit_min) / delta
    else:
        scaled = 0.0
    minimum, maximum = _feature_range(context)
    scaled_point = minimum + scaled * (maximum - minimum)
    return scaled_point


def _l2_minmax_transform(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> Number:
    fit_data = get_target_from_previous_or_self(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transformed = kwargs.get_node(keyword=target)
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transformed, nodes.NodeNG):
        raise TypeError("MinMaxScaler inputs must resolve to AST nodes")
    fit_min = context.state.property_resolver.get_property(node=fit_data, property="min", column_name=context.target_column)
    fit_max = context.state.property_resolver.get_property(node=fit_data, property="max", column_name=context.target_column)
    l2_norm = context.state.property_resolver.get_property(
        node=transformed, property="l2_norm", column_name=context.target_column
    )
    row_count = context.state.property_resolver.get_property(
        node=transformed, property="row_count", column_name=context.target_column
    )
    data_sum = context.state.property_resolver.get_property(node=transformed, property="sum", column_name=context.target_column)
    range_min, range_max = _feature_range(context)
    fit_range = fit_max - fit_min
    if fit_range == 0:
        return abs(range_min) * numpy.sqrt(row_count)
    alpha = (range_max - range_min) / fit_range
    beta = range_min - alpha * fit_min
    sum_squares = alpha**2 * l2_norm**2 + 2 * alpha * beta * data_sum + row_count * beta**2
    return numpy.sqrt(sum_squares)


@multi_guarantee(
    guarantee_id="MMS-0008",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def minmax_scaler_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="MMS-0012",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def minmax_scaler_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


@multi_guarantee(
    guarantee_id="MMS-0013",
    api_endpoints=(f"{_ENDPOINT}.inverse_transform",),
    applies_to=(INDEX_LINEAGE,),
)
def minmax_scaler_inverse_transform_index(context: GuaranteeCalculationContext) -> NoIndex:
    """`inverse_transform` returns an array, which has no index; `set_output` does not apply to it."""
    lineage = NoIndex()
    return lineage


def _clips_values(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether `transform` with `clip=True` receives values outside the range of the fitted data, which are then
    clipped. `fit_transform` maps its own input into `feature_range`, so nothing is clipped. Correlations involve every
    feature, so for them, any feature that is clipped counts.
    """
    endpoint = context.state.call_name_resolver.resolve(context.node)
    if endpoint != f"{_ENDPOINT}.transform":
        # The fitted data lies within its own range.
        return False
    clips = constructor_value_is(context, parameter="clip", expected=True)
    if not clips:
        # Without `clip`, values outside the fitted range are scaled like any other value.
        return False
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transformed = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    if context.property_name == "spearman":
        columns = context.state.property_resolver.get_property(node=transformed, property="columns")
    else:
        columns = [context.target_column]
    for column in columns:
        fit_min, fit_max = context.state.property_resolver.get_properties(
            node=fit_data, properties=["min", "max"], column_name=column
        )
        transform_min, transform_max = context.state.property_resolver.get_properties(
            node=transformed, properties=["min", "max"], column_name=column
        )
        if transform_min < fit_min or transform_max > fit_max:
            return True
    # Every value lies within the fitted range, so nothing is clipped.
    return False
