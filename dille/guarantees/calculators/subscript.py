from typing import Generator, Tuple

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError


# TODO: The subscript calculators below are specific to subscripts; move them to their guarantee definitions (#98).
def columns_after_subscript(context: GuaranteeCalculationContext) -> list[str]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    slice_node = kwargs.get(keyword="slice")
    columns = __columns_after_subscript(slice_node, context)
    columns = list(columns)
    return columns


def __columns_after_subscript(slice_node: nodes.NodeNG, context: GuaranteeCalculationContext) -> Generator[str, None, None]:
    """Helper method that can somewhat resolve the value of the columns."""
    if isinstance(slice_node, nodes.Const):
        yield slice_node.value
    elif isinstance(slice_node, nodes.List):
        for ele in slice_node.elts:
            if not isinstance(ele, nodes.NodeNG):
                raise TypeError(f"Expected an AST node in the subscript list, got {type(ele).__name__}")
            col = __columns_after_subscript(ele, context)
            yield from col
    elif isinstance(slice_node, AstroidName):
        value = context.state.data_tracer.resolve_to_assigned_value_node(slice_node)
        if isinstance(value, nodes.Const | nodes.List):
            yield from __columns_after_subscript(value, context)
        else:
            columns = context.state.property_resolver.get_property(node=slice_node, property="columns", prop_type=list[str])
            yield from columns
    else:
        # Other keys are valid as well (e.g., a boolean mask or a slice, which keep every column), but are not resolved yet.
        raise GuaranteeNotImplementedError(f"Subscript guarantees do not support keys of type {type(slice_node).__name__}")


def column_count_after_subscript(context: GuaranteeCalculationContext) -> int:
    cols = columns_after_subscript(context)
    n_cols = len(cols)
    return n_cols


def shape_after_subscript(context: GuaranteeCalculationContext) -> Tuple[int, int]:
    n_cols = column_count_after_subscript(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df = kwargs.get(keyword="self")
    shape = context.state.property_resolver.get_property(node=df, property="shape")
    new_shape = (shape[0], n_cols)
    return new_shape


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def is_series_subscript(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> bool:
    """
    Tests whether a value is assigned a single-label column selection (e.g., `df["a"]`), which returns a Series.
    The subscript guarantees model such a Series as a single-column frame, so it is otherwise indistinguishable.
    """
    if not isinstance(node, AstroidName):
        # Only names are traced back to their assigned values.
        return False
    value = context.state.data_tracer.resolve_to_assigned_value_node(node)
    if not isinstance(value, nodes.Subscript):
        # Only subscripts are recognized as a source of a Series.
        return False
    slice_node = value.slice
    if isinstance(slice_node, AstroidName):
        slice_node = context.state.data_tracer.resolve_to_assigned_value_node(slice_node)
    is_series = isinstance(slice_node, nodes.Const)
    return is_series
