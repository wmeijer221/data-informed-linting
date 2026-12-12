"""
Guarantees of `sklearn.preprocessing.QuantileTransformer.fit_transform`, which maps every feature through its empirical
cumulative distribution. Missing values are ignored while fitting and kept while transforming.

The map is strictly increasing between the fitted quantiles, also when quantiles coincide (scikit-learn averages the
forward and backward interpolation), so distinct values stay distinct. It is not when values are clipped: with
`output_distribution="normal"`, outputs in the extreme tails are clipped to fixed bounds, and when the data has more
rows than `subsample` (10,000 by default), the quantiles are estimated on a random subsample, so values beyond its
range are mapped to the same bound.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import constructor_value_is, get_constructor_kwargs
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property

_ENDPOINTS = ("sklearn.preprocessing.QuantileTransformer.fit_transform",)


@multi_guarantee(
    guarantee_id="QT-0001",
    api_endpoints=_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape", "hasna"),
)
def quantile_transformer_structure(context: GuaranteeCalculationContext) -> Any:
    """Every feature is transformed on its own, and missing values are kept."""
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="QT-0002",
    api_endpoints=_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: _is_strictly_increasing(context),
)
def quantile_transformer_order_invariants(context: GuaranteeCalculationContext) -> Any:
    """Without clipping, the map is strictly increasing, which keeps the distinct values and their ranks."""
    return inherit_property(context, data_parameter="X")


@multi_non_derivable_guarantee(
    guarantee_id="QT-0003",
    api_endpoints=_ENDPOINTS,
    applies_to=("nunique", "spearman"),
    precondition=lambda context: not _is_strictly_increasing(context),
    reason="Values in the extreme tails (with a normal output distribution) or beyond the range of a random subsample "
    "are clipped to the same bound, which merges values depending on the distribution",
)
def quantile_transformer_clipped_order_statistics() -> None:
    """How many values are clipped depends on the data, and on the random subsample."""


@multi_guarantee(
    guarantee_id="QT-0004",
    api_endpoints=_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def quantile_transformer_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _is_strictly_increasing(context: GuaranteeCalculationContext) -> bool:
    """Tests whether the output is uniform and the quantiles are calculated on every row."""
    is_uniform = constructor_value_is(context, parameter="output_distribution", expected="uniform")
    if not is_uniform:
        # Outputs in the tails of a normal distribution are clipped.
        return False
    constructor_kwargs = get_constructor_kwargs(context)
    subsample = constructor_kwargs.get_const(keyword="subsample")
    if subsample is None:
        # Every row is used to calculate the quantiles.
        return True
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    uses_every_row = row_count <= subsample
    return uses_every_row
