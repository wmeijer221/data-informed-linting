from typing import Generator, Tuple

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.tracing.column_attributes import is_column_attribute


# TODO: The subscript calculators below are specific to subscripts; move them to their guarantee definitions (#98).
def columns_after_subscript(context: GuaranteeCalculationContext) -> list[str]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    slice_node = kwargs.get_node(keyword="slice")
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
        value = _resolve_assigned_value(context, name=slice_node)
        if isinstance(value, nodes.Const | nodes.List):
            yield from __columns_after_subscript(value, context)
        else:
            columns = context.state.property_resolver.get_property(node=slice_node, property="columns", prop_type=list[str])
            yield from columns
    else:
        # TODO: Raise `GuaranteeNotImplementedError` instead, or a `ValueError` if this case should not be supported (#99).
        raise NotImplementedError(f"`columns_after_subscript` with `{type(slice_node)=}`.")


def column_count_after_subscript(context: GuaranteeCalculationContext) -> int:
    cols = columns_after_subscript(context)
    n_cols = len(cols)
    return n_cols


def shape_after_subscript(context: GuaranteeCalculationContext) -> Tuple[int, int]:
    n_cols = column_count_after_subscript(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df = kwargs.get_node(keyword="self")
    shape = context.state.property_resolver.get_property(node=df, property="shape")
    new_shape = (shape[0], n_cols)
    return new_shape


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def is_series_subscript(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> bool:
    """
    Tests whether a value is assigned a single-label column selection (e.g., `df["a"]`, or `df.a`), which returns a Series.
    The subscript guarantees model such a Series as a single-column frame, so it is otherwise indistinguishable. A column
    that is read as an attribute is a Series also where it is used directly, as the preprocessing doesn't split it from the
    method called on it (e.g., `df.a` in `df.a.map(d)`).
    """
    if isinstance(node, nodes.Attribute):
        is_series = is_column_attribute(node, context.state)
        return is_series
    if not isinstance(node, AstroidName):
        # Only names are traced back to their assigned values.
        # TODO: A single-label subscript that is used directly (e.g., `df["a"]` in `pandas.concat([df["a"], s])`) isn't
        # recognized, unlike the column attribute above (#102).
        return False
    value = _resolve_assigned_value(context, name=node)
    if isinstance(value, nodes.Attribute):
        # A column that is read as an attribute (e.g., `s = df.a`) is a Series, like its subscript (`s = df["a"]`).
        is_series = is_column_attribute(value, context.state)
        return is_series
    if not isinstance(value, nodes.Subscript):
        # Only subscripts are recognized as a source of a Series.
        return False
    slice_node = value.slice
    if isinstance(slice_node, AstroidName):
        slice_node = context.state.data_tracer.resolve_to_assigned_value_node(slice_node)
    is_series = isinstance(slice_node, nodes.Const)
    return is_series


def _resolve_assigned_value(context: GuaranteeCalculationContext, *, name: AstroidName) -> nodes.NodeNG | None:
    """
    Returns the value of the object that a name refers to, through its canonical name.

    HACK: `DataTracer.resolve_to_assigned_value_node` returns the whole tuple for a tuple alias (e.g., `(x, y)` for `a` in
    `a, b = x, y`), while `DataTracer.resolve_to_canonical_name_node` resolves `a` through `x`.
    TODO: Look up the value directly once the data tracer follows tuple aliases there (#167).
    """
    canonical_name = context.state.data_tracer.resolve_to_canonical_name_node(name)
    value = context.state.data_tracer.resolve_to_assigned_value_node(canonical_name)
    return value
