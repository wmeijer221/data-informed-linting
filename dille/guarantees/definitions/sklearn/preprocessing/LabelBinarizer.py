"""
Guarantees of `sklearn.preprocessing.LabelBinarizer`, which binarizes a label vector against its sorted classes. Like
`label_binarize`, the columns are labelled by position, and a binary target gives a single indicator column.
"""

from typing import Any

import astroid.nodes as nodes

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
from dille.guarantees.util import get_value_counts_dict

_ENDPOINT = "sklearn.preprocessing.LabelBinarizer.fit_transform"


@guarantee(
    guarantee_id="LB-0001",
    api_endpoint=_ENDPOINT,
    applies_to=(*BINARIZED_STRUCTURE_PROPERTIES, *BINARIZED_STATISTICS, "spearman"),
)
def label_binarizer_properties(context: GuaranteeCalculationContext) -> Any:
    """The classes are the sorted distinct labels, so every indicator is set for at least one row."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    labels = kwargs.get_node(keyword="y", node_type=nodes.NodeNG)
    label_columns = context.state.property_resolver.get_property(node=labels, property="columns")
    if len(label_columns) != 1:
        raise GuaranteeNotImplementedError("Binarizing multilabel targets is not supported")
    value_counts = get_value_counts_dict(context, node=labels, column=label_columns[0])
    try:
        classes = sorted(value_counts)
    except TypeError as ex:
        raise GuaranteeNotImplementedError("The classes cannot be ordered like numpy.unique orders them") from ex
    layout = build_binarized_layout(context, labels=labels, classes=classes)
    prop = calculate_binarized_property(context, labels=labels, layout=layout)
    return prop


@multi_guarantee(
    guarantee_id="LB-0002",
    api_endpoints=(_ENDPOINT,),
    applies_to=(INDEX_LINEAGE,),
)
def label_binarizer_index(context: GuaranteeCalculationContext) -> NoIndex:
    """The binarized labels are an array (or a sparse matrix), which has no index; `set_output` does not apply to them."""
    lineage = NoIndex()
    return lineage
