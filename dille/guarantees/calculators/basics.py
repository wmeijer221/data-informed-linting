from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext


def inherit_property(context: GuaranteeCalculationContext, *, data_parameter: str) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    inherited_from = kwargs.get_node(keyword=data_parameter)
    if not isinstance(inherited_from, nodes.NodeNG):
        raise TypeError("inherited_form should be a NodeNG object")
    prop = context.state.property_resolver.get_property(
        node=inherited_from, property=context.property_name, column_name=context.target_column
    )
    return prop


def any_column_has_missing_values(context: GuaranteeCalculationContext, *, data_parameter: str) -> bool:
    """Tests whether any column of the call's input data, not only the target column, contains missing values."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword=data_parameter, node_type=nodes.NodeNG)
    columns = context.state.property_resolver.get_property(node=data, property="columns", prop_type=list[str])
    has_missing_values = any(
        context.state.property_resolver.get_property(node=data, property="hasna", column_name=column, prop_type=bool)
        for column in columns
    )
    return has_missing_values
