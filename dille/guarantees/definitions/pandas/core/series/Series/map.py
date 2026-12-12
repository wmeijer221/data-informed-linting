"""
Guarantees of `Series.map`, which maps every value through a dict or a function; values without a key in a dict become
missing. A Series selected from a DataFrame resolves to `DataFrame.map` instead, which supports the same mappers.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.value_mapping import MAPPED_VALUE_PROPERTIES, map_elementwise
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.series.Series.util import get_series_method_endpoints

_MAP_ENDPOINTS = get_series_method_endpoints(method="map")


@multi_guarantee(
    guarantee_id="SER-0001",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def series_map_structure(context: GuaranteeCalculationContext) -> Any:
    """Mapping values keeps every row, and the name of the Series."""
    return inherit_property(context, data_parameter="self")


@multi_guarantee(
    guarantee_id="SER-0002",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=MAPPED_VALUE_PROPERTIES,
)
def series_map_value_statistics(context: GuaranteeCalculationContext) -> Any:
    """Maps the distinct values through the dict or function, honouring `na_action`, and re-aggregates them."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="self")
    na_action = kwargs.get_const(keyword="na_action")
    mapped = map_elementwise(
        context,
        node=data,
        column=context.target_column,
        mapper=kwargs.get_node(keyword="arg"),
        na_action=na_action,
        allows_dict=True,
    )
    prop = mapped.get_property(context.property_name)
    return prop


@multi_guarantee(
    guarantee_id="SER-0005",
    api_endpoints=_MAP_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def series_map_index(context: GuaranteeCalculationContext) -> Any:
    """Mapping the values keeps every row with its index entry."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    series = kwargs.get_node(keyword="self", node_type=nodes.NodeNG)
    index_property = inherit_index_property(context, data=series)
    return index_property
