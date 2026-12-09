"""
Guarantees of `sklearn.preprocessing.label_binarize`, which encodes a label vector as one indicator column per class of
`classes`, in that order. Like a DataFrame of the resulting array, the columns are labelled by position (`0`, `1`, ...).
For a binary target (at most two distinct labels) with two classes, only the indicator of the second class is kept,
and a single class gives a single column of `neg_label`.
"""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.definitions.sklearn.preprocessing.binarization_util import (
    BINARIZED_STATISTICS,
    BINARIZED_STRUCTURE_PROPERTIES,
    build_binarized_layout,
    calculate_binarized_property,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError

_ENDPOINT = "sklearn.preprocessing.label_binarize"


@guarantee(
    guarantee_id="LBZ-0001",
    api_endpoint=_ENDPOINT,
    applies_to=(*BINARIZED_STRUCTURE_PROPERTIES, *BINARIZED_STATISTICS, "spearman"),
)
def label_binarize_properties(context: GuaranteeCalculationContext) -> Any:
    """The columns follow from the required `classes` argument; their statistics from how often each class occurs."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    labels = kwargs.get_node(keyword="y", node_type=nodes.NodeNG)
    classes_node = kwargs.get_node(keyword="classes")
    classes = resolve_static_value(context.state.data_tracer, node=classes_node)
    if not isinstance(classes, list | tuple):
        raise GuaranteeNotImplementedError(f"label_binarize guarantees require a list of classes, received {classes!r}")
    layout = build_binarized_layout(context, labels=labels, classes=list(classes))
    prop = calculate_binarized_property(context, labels=labels, layout=layout)
    return prop


@multi_guarantee(
    guarantee_id="LBZ-0002",
    api_endpoints=(_ENDPOINT,),
    applies_to=(INDEX_LINEAGE,),
)
def label_binarize_index(context: GuaranteeCalculationContext) -> NoIndex:
    """The binarized labels are an array (or a sparse matrix), which has no index."""
    lineage = NoIndex()
    return lineage
