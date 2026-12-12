"""Helpers shared by the guarantees of the scikit-learn feature selectors."""

from numbers import Integral
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext

# The statistics of the input columns, which are propagated through feature selection (see the package docstring).
PROPAGATED_PROPERTIES = ("columns", "nunique", "hasna", "spearman", "row_count")
SELECTED_STRUCTURE_PROPERTIES = ("column_count", "shape")


def inherit_selector_input(context: GuaranteeCalculationContext) -> Any:
    """
    Design decision (feature selection): `columns` is the full set of input columns, and every statistic is inherited
    as if nothing was selected. Every row is kept, so `row_count` is inherited as well.
    """
    data = get_selector_input(context)
    prop = context.state.property_resolver.get_property(
        node=data, property=context.property_name, column_name=context.target_column
    )
    return prop


def calculate_selected_structure(context: GuaranteeCalculationContext, *, selected_count: int) -> Any:
    """
    Design decision (feature selection): the structure follows from the input's `row_count` and the number of selected
    features, which is derived from the input's `column_count` and the explicit arguments only, never from `columns`.
    """
    if context.property_name == "column_count":
        return selected_count
    data = get_selector_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.target_column is not None:
        # Mirrors the `shape` shadow property, which reports the shape of the requested column.
        shape = (row_count,)
        return shape
    shape = (row_count, selected_count)
    return shape


def get_input_column_count(context: GuaranteeCalculationContext) -> int:
    data = get_selector_input(context)
    column_count = context.state.property_resolver.get_property(node=data, property="column_count")
    return column_count


def get_selector_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    return data


def is_integer(value: Any) -> bool:
    is_integer_value = isinstance(value, Integral) and not isinstance(value, bool)
    return is_integer_value
