"""Helpers shared by the guarantees of several `pandas.DataFrame` methods."""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import argument_equals, get_const_or_sequence
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import CORRELATION_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.util import select_target_columns

DATAFRAME_ENDPOINTS = ("pandas.DataFrame", "pandas.core.frame.DataFrame")
_AXES = dict([(0, 0), ("index", 0), ("rows", 0), (1, 1), ("columns", 1)])
_SHADOW_PROPERTIES = load_shadow_properties()
_CORRELATION_PROPERTIES = tuple(name for name, prop in _SHADOW_PROPERTIES.items() if CORRELATION_TAG in prop.tags)


def get_method_endpoints(*, method: str) -> tuple[str, ...]:
    """Returns the endpoints of a DataFrame method, for every name of the DataFrame class."""
    endpoints = tuple(f"{api}.{method}" for api in DATAFRAME_ENDPOINTS)
    return endpoints


def get_self(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """Returns the DataFrame on which the current method is called."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = kwargs.get_node(keyword="self", node_type=nodes.NodeNG)
    return df_self


def get_dataframe_axis(kwargs: EnrichedKwargs) -> int:
    """Resolves the `axis` argument of a DataFrame method to 0 (rows) or 1 (columns)."""
    axis = kwargs.get_const(keyword="axis")
    if axis is None:
        # pandas applies methods whose `axis` is `None` to the rows.
        return 0
    if axis not in _AXES:
        raise ValueError(f"DataFrame has no axis {axis!r}")
    normalized_axis = _AXES[axis]
    return normalized_axis


def ignores_index(kwargs: EnrichedKwargs) -> bool:
    """Tests whether `ignore_index` (of `sort_values`, `dropna`, `sample`, ...) replaces the index by a default index."""
    if not kwargs.has(keyword="ignore_index"):
        # Methods without the argument keep the index.
        return False
    replaces_index = argument_equals(kwargs, keyword="ignore_index", expected=True)
    return replaces_index


def get_subset_columns(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG) -> list[Any]:
    """Resolves the columns that a method such as `dropna` or `drop_duplicates` considers: `subset`, or all columns."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    subset = get_const_or_sequence(kwargs, keyword="subset")
    if subset is None:
        self_columns = context.state.property_resolver.get_property(node=df_self, property="columns")
        subset_columns = list(self_columns)
        return subset_columns
    if not isinstance(subset, list):
        subset_columns = [subset]
        return subset_columns
    return subset


def inherit_column_subset(context: GuaranteeCalculationContext, *, data: nodes.NodeNG, columns: list[Any]) -> Any:
    """
    Calculates a property of a result that keeps the rows of `data` and a subset of its `columns`, in the given order
    (e.g., `drop`, `set_index`, or `filter`). The kept columns are unchanged, so their properties are inherited, except
    that their correlations only include the kept columns. A `KeyError` is raised for columns that are not kept.
    """
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    sources = {column: column for column in columns}
    prop = inherit_relabelled_property(context, data=data, columns=columns, sources=sources)
    return prop


def inherit_relabelled_property(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, columns: list[Any], sources: dict[Any, Any]
) -> Any:
    """
    Calculates a property of a result whose `columns` are taken from `data`, where `sources` maps every result label to
    the label of the column in `data` that holds its values. Correlations are relabelled the same way.
    """
    if context.property_name == "row_count":
        row_count = context.state.property_resolver.get_property(node=data, property="row_count")
        return row_count
    if context.property_name == "shape" and context.target_column is None:
        row_count = context.state.property_resolver.get_property(node=data, property="row_count")
        shape = (row_count, len(columns))
        return shape
    if context.target_column is None:
        raise ValueError(f"Property {context.property_name!r} requires a target column")
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    if columns.count(context.target_column) > 1:
        raise ValueError(f"Column {context.target_column!r} is not unique")
    source = sources[context.target_column]
    prop = context.state.property_resolver.get_property(node=data, property=context.property_name, column_name=source)
    is_correlation = context.property_name in _CORRELATION_PROPERTIES
    if not is_correlation:
        return prop
    relabelled_correlation = {label: prop[sources[label]] for label in columns if sources[label] in prop}
    return relabelled_correlation
