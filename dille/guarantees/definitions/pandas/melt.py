"""
Guarantees of `pandas.melt`, which unpivots the value columns of a frame into rows: the result has the `id_vars`
columns, a column with the name of the value column of each row (`var_name`, by default `variable`), and a column with
its value (`value_name`, by default `value`). Every input row appears once per value column.
"""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import argument_equals, is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_NAME, INDEX_PROPERTIES, Unknown, resolve_index_name
from dille.guarantees.calculators.index_lineage_helpers import fresh_index_property
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_ENDPOINT = "pandas.melt"
# pandas uses the name of the columns axis if it has one, which is assumed not to be the case.
_DEFAULT_VAR_NAME = "variable"


@guarantee(
    guarantee_id="PD-0024",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape", "nunique", "value_counts", "hasna"),
)
def melt_properties(context: GuaranteeCalculationContext) -> Any:
    """
    The `id_vars` columns repeat every input row once per value column, so their set of values is unchanged. The
    variable column holds every value column's name once per input row, and the value column pools the values of all
    value columns.
    """
    frame = _get_frame(context)
    id_vars, value_vars = _get_variables(context)
    var_name, value_name = _get_output_names(context)
    columns = [*id_vars, var_name, value_name]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    input_row_count = context.state.property_resolver.get_property(node=frame, property="row_count")
    row_count = input_row_count * len(value_vars)
    if context.property_name == "row_count":
        return row_count
    if context.property_name == "shape":
        shape = (row_count, len(columns)) if context.target_column is None else (row_count,)
        return shape
    if context.target_column in id_vars:
        prop = _calculate_id_property(context, repetitions=len(value_vars))
        return prop
    if context.target_column == var_name:
        prop = _calculate_variable_property(context, value_vars=value_vars, input_row_count=input_row_count)
        return prop
    if context.target_column == value_name:
        prop = _calculate_value_property(context, value_vars=value_vars)
        return prop
    raise KeyError(f"Column {context.target_column!r} is not part of the melted result")


@non_derivable_guarantee(
    guarantee_id="PD-0025",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman",),
    reason="Melting reshapes the rows, so values are paired differently across columns",
)
def melt_correlation() -> None:
    """The value column pools several columns, whose pairing with the id columns depends on the joint distribution."""


@guarantee(
    guarantee_id="PD-0035",
    api_endpoint=_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def melt_index(context: GuaranteeCalculationContext) -> Any:
    """
    Melting stacks the value columns, which gives a new default index (`ignore_index=True`, the default). Otherwise, the
    index entries of the input repeat once per value column, so the index is unknown, but its name is kept.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    ignores_index = not argument_equals(kwargs, keyword="ignore_index", expected=False)
    if ignores_index:
        index_property = fresh_index_property(context)
        return index_property
    if context.property_name == INDEX_NAME:
        frame = kwargs.get_node(keyword="frame", node_type=nodes.NodeNG)
        name = resolve_index_name(context, node=frame)
        return name
    lineage = Unknown()
    return lineage


def _get_frame(context: GuaranteeCalculationContext) -> Any:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frame = kwargs.get_node(keyword="frame")
    return frame


def _get_variables(context: GuaranteeCalculationContext) -> tuple[list[Any], list[Any]]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="col_level"):
        raise GuaranteeNotImplementedError("melt guarantees do not support `col_level`")
    frame = _get_frame(context)
    frame_columns = context.state.property_resolver.get_property(node=frame, property="columns")
    columns = list(frame_columns)
    id_vars = _get_labels(context, keyword="id_vars")
    value_vars = _get_labels(context, keyword="value_vars")
    missing_columns = [column for column in (*id_vars, *value_vars) if column not in columns]
    if len(missing_columns) > 0:
        raise KeyError(f"The following id_vars or value_vars are not present in the DataFrame: {missing_columns!r}")
    if not is_given(kwargs, keyword="value_vars"):
        value_vars = [column for column in columns if column not in id_vars]
    return id_vars, value_vars


def _get_labels(context: GuaranteeCalculationContext, *, keyword: str) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not is_given(kwargs, keyword=keyword):
        labels = list()
        return labels
    value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=keyword))
    labels = list(value) if isinstance(value, list | tuple) else [value]
    return labels


def _get_output_names(context: GuaranteeCalculationContext) -> tuple[Any, Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    var_name = kwargs.get_const(keyword="var_name") if is_given(kwargs, keyword="var_name") else _DEFAULT_VAR_NAME
    value_name = kwargs.get_const(keyword="value_name")
    return var_name, value_name


def _calculate_id_property(context: GuaranteeCalculationContext, *, repetitions: int) -> Any:
    frame = _get_frame(context)
    if context.property_name != "value_counts":
        prop = context.state.property_resolver.get_property(
            node=frame, property=context.property_name, column_name=context.target_column
        )
        return prop
    value_counts = get_value_counts_dict(context, node=frame, column=context.target_column)
    repeated_counts = {value: count * repetitions for value, count in value_counts.items()}
    return repeated_counts


def _calculate_variable_property(context: GuaranteeCalculationContext, *, value_vars: list[Any], input_row_count: int) -> Any:
    match context.property_name:
        case "nunique":
            prop = len(value_vars) if input_row_count > 0 else 0
        case "value_counts":
            prop = {column: input_row_count for column in value_vars if input_row_count > 0}
        case "hasna":
            # Every row holds the name of its value column.
            return False
        case _:
            raise ValueError(f"The melt guarantee does not apply to property {context.property_name!r}")
    return prop


def _calculate_value_property(context: GuaranteeCalculationContext, *, value_vars: list[Any]) -> Any:
    frame = _get_frame(context)
    if context.property_name == "hasna":
        hasna = any(
            context.state.property_resolver.get_property(node=frame, property="hasna", column_name=column)
            for column in value_vars
        )
        return hasna
    pooled_counts = dict()
    for column in value_vars:
        value_counts = get_value_counts_dict(context, node=frame, column=column)
        for value, count in value_counts.items():
            pooled_counts[value] = pooled_counts.get(value, 0) + count
    if context.property_name == "nunique":
        nunique = len(pooled_counts)
        return nunique
    sorted_counts = sorted(pooled_counts.items(), key=lambda item: item[1], reverse=True)
    value_counts = dict(sorted_counts)
    return value_counts
