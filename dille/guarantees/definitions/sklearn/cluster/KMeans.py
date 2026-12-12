"""
Guarantees of `sklearn.cluster.KMeans.fit_predict`, which returns the cluster label of every sample as a 1-D array.
Like a DataFrame of that array, its single column is labelled `0`.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns

_ENDPOINT = "sklearn.cluster.KMeans.fit_predict"
_LABEL_COLUMN = 0


@guarantee(
    guarantee_id="KM-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns",),
)
def kmeans_labels_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """The labels form a single column."""
    columns = [_LABEL_COLUMN]
    target_columns = select_target_columns(context, columns)
    return target_columns


@guarantee(
    guarantee_id="KM-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("column_count",),
)
def kmeans_labels_column_count(context: GuaranteeCalculationContext) -> int:
    """The labels are a 1-D array."""
    # A single column of labels.
    return 1


@guarantee(
    guarantee_id="KM-0004",
    api_endpoint=_ENDPOINT,
    applies_to=("row_count", "shape"),
)
def kmeans_labels_rows(context: GuaranteeCalculationContext) -> Any:
    """Every sample gets a label, so there are as many labels as input rows."""
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    shape = (row_count,)
    return shape


@guarantee(
    guarantee_id="KM-0005",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
)
def kmeans_labels_hasna(context: GuaranteeCalculationContext) -> bool:
    """KMeans rejects missing values, and every sample gets a label."""
    # Missing values are rejected before clustering.
    return False


@guarantee(
    guarantee_id="KM-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique",),
)
def kmeans_labels_nunique(context: GuaranteeCalculationContext) -> int:
    """
    KMeans relocates the centers of empty clusters, so every cluster gets a sample when there are at least `n_clusters`
    distinct samples. That is certain when some feature has at least `n_clusters` distinct values; otherwise, the number
    of distinct samples depends on the joint distribution of the features.
    """
    constructor_kwargs = get_constructor_kwargs(context)
    n_clusters = constructor_kwargs.get_const(keyword="n_clusters")
    if not isinstance(n_clusters, int) or isinstance(n_clusters, bool):
        raise GuaranteeNotImplementedError(f"KMeans guarantees require an integer n_clusters, received {n_clusters!r}")
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if row_count < n_clusters:
        # TODO: This invalid configuration should be reported by a rule rather than by a guarantee (#99).
        raise ValueError(f"n_samples={row_count} should be >= n_clusters={n_clusters}")
    columns = context.state.property_resolver.get_property(node=data, property="columns")
    # If any feature has at least n_clusters unique values, we are certain there will be n_clusters unique outcomes.
    # We don't know this for sure if they're all less than that as they might be the same for which the operation
    # returns fewer unique values.
    has_enough_distinct_values = any(
        context.state.property_resolver.get_property(node=data, property="nunique", column_name=column) >= n_clusters
        for column in columns
    )
    if not has_enough_distinct_values:
        raise GuaranteeNotDerivableError(
            context, reason="The number of distinct samples depends on the joint distribution of the features"
        )
    return n_clusters


@multi_guarantee(
    guarantee_id="KM-0006",
    api_endpoints=(_ENDPOINT,),
    applies_to=(INDEX_LINEAGE,),
)
def kmeans_fit_predict_index(context: GuaranteeCalculationContext) -> NoIndex:
    """The predicted clusters are an array, which has no index."""
    lineage = NoIndex()
    return lineage


def _get_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    return data
