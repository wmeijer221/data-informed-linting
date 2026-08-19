from typing import Generator, Tuple

import astroid.nodes as nodes

from dille.astroid.types import AstroidName
from dille.exceptions import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext


def columns_after_subscript(context: GuaranteeCalculationContext) -> list[str]:
    slice_node = context.kwargs.get(keyword="slice")
    columns = __columns_after_subscript(slice_node, context)
    columns = list(columns)
    return columns


def __columns_after_subscript(slice_node: nodes.NodeNG, context: GuaranteeCalculationContext) -> Generator[str, None, None]:
    """Helper method that can somewhat resolve the value of the columns."""
    if isinstance(slice_node, nodes.Const):
        yield slice_node.value
    elif isinstance(slice_node, nodes.List):
        for ele in slice_node.elts:
            assert isinstance(ele, nodes.NodeNG), type(ele)
            col = __columns_after_subscript(ele, context)
            yield from col
    elif isinstance(slice_node, AstroidName):
        value = context.data_tracer.resolve_to_assigned_value_node(slice_node)
        if isinstance(value, nodes.Const | nodes.List):
            yield from __columns_after_subscript(value, context)
        else:
            columns = context.property_resolver.get_properties(node=slice_node, properties="columns")
            yield from columns
    else:
        raise DilleNotImplementedError(f"`columns_after_subscript` with `{type(slice_node)=}`.")


def column_count_after_subscript(context: GuaranteeCalculationContext) -> int:
    cols = columns_after_subscript(context)
    n_cols = len(cols)
    return n_cols


def shape_after_subscript(context: GuaranteeCalculationContext) -> Tuple[int, int]:
    n_cols = column_count_after_subscript(context)
    df = context.kwargs.get(keyword="self")
    shape = context.property_resolver.get_properties(node=df, properties="shape")
    new_shape = (shape[0], n_cols)
    return new_shape
