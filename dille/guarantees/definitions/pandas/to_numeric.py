from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.pandas import no_hasna_when_input_is_valid
from dille.guarantees.decorators import guarantee

_ENDPOINT = "pandas.to_numeric"


def _errors_is(context: GuaranteeCalculationContext, expected: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    result = kwargs.get_const(keyword="errors") == expected
    return result


@guarantee(
    guarantee_id="PN-0006",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "raise"),
)
def to_numeric_raise_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(
    guarantee_id="PN-0007",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "ignore"),
)
def to_numeric_ignore_hasna(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="arg")


@guarantee(
    guarantee_id="PN-0008",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _errors_is(context, "coerce"),
)
def to_numeric_coerce_hasna(context: GuaranteeCalculationContext) -> bool:
    return no_hasna_when_input_is_valid(context)


@guarantee(
    guarantee_id="PN-0009",
    api_endpoint=_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("hasna", *INDEX_PROPERTIES),
)
def to_numeric_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="arg")


@guarantee(
    guarantee_id="PN-0010",
    api_endpoint=_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def to_numeric_index(context: GuaranteeCalculationContext) -> Any:
    """
    Converting a Series keeps its index. Converting an array (or a list) returns an array, which the lineage of the
    input already describes as having no index.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="arg", node_type=nodes.NodeNG)
    index_property = inherit_index_property(context, data=data)
    return index_property
