"""
Guarantees of `sklearn.preprocessing.StandardScaler`, which centers every feature on its mean and scales it to unit
variance (both fitted per feature, and both optional through `with_mean` and `with_std`).

- Every feature is scaled on its own, so the structure and missing values are kept.
- A positive affine transformation preserves the order and the distinct values, so `nunique` and correlations are kept.
- Point statistics and the L2 norm follow from the fitted mean and standard deviation; with `fit_transform`, the mean
  and standard deviation of every feature are 0 and 1.
- `inverse_transform` applies the inverse transformation.
- The result is a NumPy array, unless `set_output` configures another container.
"""

from numbers import Number
from typing import Any

import astroid.nodes as nodes
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, INDEX_PROPERTIES, NoIndex
from dille.guarantees.calculators.sklearn_util import transformer_output_is_nd_array
from dille.guarantees.calculators.util import get_target_from_previous_or_self
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINT = "sklearn.preprocessing.StandardScaler"
_FIT_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")
_PREVIOUS_FIT = (f"{_ENDPOINT}.fit", f"{_ENDPOINT}.fit_transform")


def _constructor_value(context: GuaranteeCalculationContext, parameter: str, default: Any) -> Any:
    if not isinstance(context.node, nodes.Call):
        return default
    constructor = context.state.call_tracer.get_constructor_of(context.node)
    if not isinstance(constructor, nodes.Call):
        return default
    kwargs = context.state.node_kwarg_resolver.get(constructor)
    result = kwargs.get_const(keyword=parameter)
    return result


def _has_constructor_values(context: GuaranteeCalculationContext, **expected: Any) -> bool:
    return all(
        _constructor_value(context, parameter, {"with_mean": True, "with_std": True}[parameter]) == value
        for parameter, value in expected.items()
    )


@multi_guarantee(
    guarantee_id="SS-0002",
    api_endpoints=_FIT_TRANSFORM_ENDPOINTS,
    applies_to=("hasna",),
)
def standard_scaler_hasna(context: GuaranteeCalculationContext) -> bool:
    """StandardScaler disregards missing values while fitting and keeps them while transforming."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="SS-0003",
    api_endpoints=_FIT_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def standard_scaler_dtype(context: GuaranteeCalculationContext) -> str:
    return "float64"


@guarantee(
    guarantee_id="SS-0004",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("columns", "column_count", "shape", "nunique", "row_count", "spearman"),
)
def standard_scaler_transform_structure(context: GuaranteeCalculationContext) -> Any:
    """
    Every feature is mapped by a positive affine function (a zero scale is replaced by one), which keeps distinct values
    distinct and preserves their ranks.
    """
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="SS-0005",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("*",),
    applies_not_to=(
        "columns",
        "column_count",
        "shape",
        "nunique",
        "spearman",
        "row_count",
        "hasna",
        "dtype",
        "is_nd_array",
        *INDEX_PROPERTIES,
    ),
    precondition=lambda context: _has_constructor_values(context, with_mean=False, with_std=False),
)
def standard_scaler_transform_no_scaling(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="SS-0006",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("mean", "min", "max"),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=True),
)
def standard_scaler_transform_zscore_point(context: GuaranteeCalculationContext) -> Number:
    return _point_statistic_after_zscore(context, target="X", previous_target="X", from_previous=_PREVIOUS_FIT)


@guarantee(
    guarantee_id="SS-0007",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("mean", "min", "max"),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=False),
)
def standard_scaler_transform_offset_point(context: GuaranteeCalculationContext) -> Number:
    return _point_statistic_after_offset(context, target="X", previous_target="X", from_previous=_PREVIOUS_FIT)


@guarantee(
    guarantee_id="SS-0008",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("l2_norm",),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=True),
)
def standard_scaler_transform_zscore_l2(context: GuaranteeCalculationContext) -> float:
    return _zscore_l2_norm(context, target="X", previous_target="X", from_previous=_PREVIOUS_FIT)


@guarantee(
    guarantee_id="SS-0009",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("l2_norm",),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=False),
)
def standard_scaler_transform_mean_centered_l2(context: GuaranteeCalculationContext) -> float:
    return _mean_centered_l2_norm(context, target="X", previous_target="X", from_previous=_PREVIOUS_FIT)


@guarantee(
    guarantee_id="SS-0010",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("l2_norm",),
    precondition=lambda context: _has_constructor_values(context, with_mean=False, with_std=True),
)
def standard_scaler_transform_std_scaled_l2(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context, target="X", previous_target="X", from_previous=_PREVIOUS_FIT)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transform_data = kwargs.get_node(keyword="X")
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transform_data, nodes.NodeNG):
        raise TypeError("StandardScaler inputs must resolve to AST nodes")
    fit_l2 = context.state.property_resolver.get_property(node=fit_data, property="l2_norm", column_name=context.target_column)
    transform_std = context.state.property_resolver.get_property(
        node=transform_data, property="std", column_name=context.target_column
    )
    return fit_l2 / transform_std


@guarantee(
    guarantee_id="SS-0011",
    api_endpoint=f"{_ENDPOINT}.transform",
    applies_to=("std",),
    precondition=lambda context: _has_constructor_values(context, with_std=True),
)
def standard_scaler_transform_std(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context, target="X", previous_target="X", from_previous=_PREVIOUS_FIT)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transform_data = kwargs.get_node(keyword="X")
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transform_data, nodes.NodeNG):
        raise TypeError("StandardScaler inputs must resolve to AST nodes")
    transform_std = context.state.property_resolver.get_property(
        node=transform_data, property="std", column_name=context.target_column
    )
    fit_std = context.state.property_resolver.get_property(node=fit_data, property="std", column_name=context.target_column)
    return transform_std / fit_std


@multi_guarantee(
    guarantee_id="SS-0012",
    api_endpoints=(f"{_ENDPOINT}.fit_transform",),
    applies_to=("mean",),
    precondition=lambda context: _has_constructor_values(context, with_mean=True),
)
def standard_scaler_fit_transform_mean(context: GuaranteeCalculationContext) -> int:
    return 0


@guarantee(
    guarantee_id="SS-0013",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("std", "variance"),
    precondition=lambda context: _has_constructor_values(context, with_std=True),
)
def standard_scaler_fit_transform_std(context: GuaranteeCalculationContext) -> int:
    return 1


@guarantee(
    guarantee_id="SS-0014",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("columns", "column_count", "shape", "nunique", "spearman", "row_count"),
)
def standard_scaler_fit_transform_structure(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="SS-0015",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("*",),
    applies_not_to=(
        "columns",
        "column_count",
        "shape",
        "nunique",
        "spearman",
        "row_count",
        "hasna",
        "dtype",
        "is_nd_array",
        *INDEX_PROPERTIES,
    ),
    precondition=lambda context: _has_constructor_values(context, with_mean=False, with_std=False),
)
def standard_scaler_fit_transform_no_scaling(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="X")


@guarantee(
    guarantee_id="SS-0016",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("min", "max"),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=True),
)
def standard_scaler_fit_transform_zscore_point(context: GuaranteeCalculationContext) -> Number:
    return _point_statistic_after_zscore(context, target="X")


@guarantee(
    guarantee_id="SS-0017",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("min", "max"),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=False),
)
def standard_scaler_fit_transform_offset_point(context: GuaranteeCalculationContext) -> Number:
    return _point_statistic_after_offset(context, target="X")


@guarantee(
    guarantee_id="SS-0018",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("l2_norm",),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=True),
)
def standard_scaler_fit_transform_zscore_l2(context: GuaranteeCalculationContext) -> float:
    return _zscore_l2_norm(context, target="X")


@guarantee(
    guarantee_id="SS-0019",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("l2_norm",),
    precondition=lambda context: _has_constructor_values(context, with_mean=True, with_std=False),
)
def standard_scaler_fit_transform_mean_centered_l2(context: GuaranteeCalculationContext) -> float:
    return _mean_centered_l2_norm(context, target="X")


@guarantee(
    guarantee_id="SS-0020",
    api_endpoint=f"{_ENDPOINT}.fit_transform",
    applies_to=("l2_norm",),
    precondition=lambda context: _has_constructor_values(context, with_mean=False, with_std=True),
)
def standard_scaler_fit_transform_std_scaled_l2(context: GuaranteeCalculationContext) -> float:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    fit_data = kwargs.get_node(keyword="X")
    if not isinstance(fit_data, nodes.NodeNG):
        raise TypeError("StandardScaler input must resolve to an AST node")
    fit_l2 = context.state.property_resolver.get_property(node=fit_data, property="l2_norm", column_name=context.target_column)
    transform_std = context.state.property_resolver.get_property(
        node=fit_data, property="std", column_name=context.target_column
    )
    return fit_l2 / transform_std


def _point_statistic_after_zscore(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> Number:
    fit_data, transformed = _fit_and_transform_data(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    transformed_value = context.state.property_resolver.get_property(
        node=transformed, property=context.property_name, column_name=context.target_column
    )
    fit_mean = context.state.property_resolver.get_property(node=fit_data, property="mean", column_name=context.target_column)
    fit_std = context.state.property_resolver.get_property(node=fit_data, property="std", column_name=context.target_column)
    return (transformed_value - fit_mean) / fit_std


def _point_statistic_after_offset(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> Number:
    fit_data, transformed = _fit_and_transform_data(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    transformed_value = context.state.property_resolver.get_property(
        node=transformed, property=context.property_name, column_name=context.target_column
    )
    fit_mean = context.state.property_resolver.get_property(node=fit_data, property="mean", column_name=context.target_column)
    return transformed_value - fit_mean


def _zscore_l2_norm(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> float:
    fit_data, transformed = _fit_and_transform_data(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    transform_std = context.state.property_resolver.get_property(
        node=transformed, property="std", column_name=context.target_column
    )
    transform_mean = context.state.property_resolver.get_property(
        node=transformed, property="mean", column_name=context.target_column
    )
    fit_l2 = context.state.property_resolver.get_property(node=fit_data, property="l2_norm", column_name=context.target_column)
    fit_sum = context.state.property_resolver.get_property(node=fit_data, property="sum", column_name=context.target_column)
    fit_shape = context.state.property_resolver.get_property(node=fit_data, property="shape", column_name=context.target_column)
    n = fit_shape[0]
    new_l2 = fit_l2**2 - 2 * transform_mean * fit_sum + n * transform_mean**2
    return float(numpy.sqrt(new_l2) / transform_std)


def _mean_centered_l2_norm(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> float:
    fit_data, transformed = _fit_and_transform_data(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    fit_l2 = context.state.property_resolver.get_property(node=fit_data, property="l2_norm", column_name=context.target_column)
    fit_sum = context.state.property_resolver.get_property(node=fit_data, property="sum", column_name=context.target_column)
    fit_shape = context.state.property_resolver.get_property(node=fit_data, property="shape", column_name=context.target_column)
    transform_mean = context.state.property_resolver.get_property(
        node=transformed, property="mean", column_name=context.target_column
    )
    new_l2 = fit_l2**2 - 2 * transform_mean * fit_sum + fit_shape[0] * transform_mean**2
    return float(numpy.sqrt(new_l2))


def _fit_and_transform_data(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: tuple[str, ...] | None = None,
) -> tuple[nodes.NodeNG, nodes.NodeNG]:
    fit_data = get_target_from_previous_or_self(
        context, target=target, previous_target=previous_target, from_previous=from_previous
    )
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    transformed = kwargs.get_node(keyword=target)
    if not isinstance(fit_data, nodes.NodeNG) or not isinstance(transformed, nodes.NodeNG):
        raise TypeError("StandardScaler inputs must resolve to AST nodes")
    return fit_data, transformed


@multi_guarantee(
    guarantee_id="SS-0021",
    api_endpoints=_FIT_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def standard_scaler_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="SS-0022",
    api_endpoints=(f"{_ENDPOINT}.inverse_transform",),
    applies_to=("columns", "column_count", "shape", "row_count", "nunique", "hasna", "spearman"),
)
def standard_scaler_inverse_transform(context: GuaranteeCalculationContext) -> Any:
    """
    `inverse_transform` applies the inverse positive affine map per feature and keeps missing values, so the structure,
    missingness, distinct values, and ranks are unchanged.
    """
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="SS-0023",
    api_endpoints=_FIT_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def standard_scaler_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


@multi_guarantee(
    guarantee_id="SS-0024",
    api_endpoints=(f"{_ENDPOINT}.inverse_transform",),
    applies_to=(INDEX_LINEAGE,),
)
def standard_scaler_inverse_transform_index(context: GuaranteeCalculationContext) -> NoIndex:
    """`inverse_transform` returns an array, which has no index; `set_output` does not apply to it."""
    lineage = NoIndex()
    return lineage
