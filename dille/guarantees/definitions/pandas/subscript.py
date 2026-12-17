from enum import Enum, auto
from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_NAME, INDEX_PROPERTIES, Unknown, is_mask_or_slice
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property, subset_index_property
from dille.guarantees.calculators.subscript import column_count_after_subscript, columns_after_subscript, shape_after_subscript
from dille.guarantees.decorators import guarantee, non_derivable_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError

# A subscript (`df[key]`, `df.loc[key]`, ...) is not a call, so it has no API endpoint of its own. The guarantee calculator
# resolves every subscript node to this pseudo-endpoint instead, regardless of the type of the subscripted value. It resolves
# a column that is read as an attribute (e.g., `df.a`) to it as well, as the subscript that pandas reads it as (`df["a"]`).
_SUBSCRIPT_ENDPOINT = "dille.guarantees.subscript"
_LOC_INDEXER = "loc"
# The properties of the columns that do not depend on which rows a subscript keeps.
_ROW_INDEPENDENT_PROPERTIES = ("dtype", "is_nd_array")
_EXCLUDED_PROPERTIES = ("columns", "shape", "column_count", "row_count", *INDEX_PROPERTIES)
_ILOC_INDEXER = "iloc"


class _Selection(Enum):
    """What a subscript selects, as far as it affects the index."""

    # Every row, with its index entry (e.g., a column selection).
    ALL_ROWS = auto()
    # A subset of the rows, with their index entries.
    SOME_ROWS = auto()
    # Rows that may repeat (e.g., a list of index entries with duplicates), or a single row (indexed by the columns).
    UNKNOWN = auto()


@guarantee(
    guarantee_id="SUB-0001",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("columns",),
)
def subscript_columns(context: GuaranteeCalculationContext) -> list[str]:
    return columns_after_subscript(context)


@guarantee(
    guarantee_id="SUB-0002",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("shape",),
    precondition=lambda context: not _filters_rows(context),
)
def subscript_shape(context: GuaranteeCalculationContext) -> tuple[int, int]:
    return shape_after_subscript(context)


@guarantee(
    guarantee_id="SUB-0003",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("column_count",),
)
def subscript_column_count(context: GuaranteeCalculationContext) -> int:
    return column_count_after_subscript(context)


@guarantee(
    guarantee_id="SUB-0004",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("*",),
    applies_not_to=_EXCLUDED_PROPERTIES,
    precondition=lambda context: not _filters_rows(context),
)
def subscript_inherited_property(context: GuaranteeCalculationContext) -> Any:
    """A subscript that keeps every row (e.g., a column selection) keeps the values of the selected columns."""
    return inherit_property(context, data_parameter="self")


@guarantee(
    guarantee_id="SUB-0005",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("row_count",),
    precondition=lambda context: not _filters_rows(context),
)
def subscript_row_count(context: GuaranteeCalculationContext) -> int:
    """A subscript that is not a boolean mask or a slice (e.g., a column selection) keeps every row."""
    return inherit_property(context, data_parameter="self")


@non_derivable_guarantee(
    guarantee_id="SUB-0006",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("row_count", "shape"),
    precondition=lambda context: _filters_rows(context),
    reason="A boolean mask or a slice keeps the rows that it selects, whose number depends on the data",
)
def subscript_filtered_rows() -> None:
    """The rows that a mask selects depend on the data, and a slice may exceed the number of rows."""


@guarantee(
    guarantee_id="SUB-0007",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def subscript_index(context: GuaranteeCalculationContext) -> Any:
    """
    Selecting columns keeps every row; selecting rows by a boolean mask, a slice, or distinct index entries or positions
    keeps a subset of them. For a DataFrame, any other key selects either columns or rows by a mask, which both keep a
    subset. The name of the index is kept, unless a single row is selected.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frame = kwargs.get_node(keyword="self", node_type=nodes.NodeNG)
    key = kwargs.get_node(keyword="slice")
    is_indexer = isinstance(frame, nodes.Attribute) and frame.attrname in (_LOC_INDEXER, _ILOC_INDEXER)
    if is_indexer:
        selection = _get_indexer_selection(context, indexer=frame.attrname, key=key)
        frame = frame.expr
    else:
        selection = _get_subscript_selection(context, frame=frame, key=key)
    match selection:
        case _Selection.ALL_ROWS:
            index_property = inherit_index_property(context, data=frame)
        case _Selection.SOME_ROWS:
            index_property = subset_index_property(context, data=frame)
        case _ if context.property_name == INDEX_NAME:
            raise GuaranteeNotImplementedError("The index of a selection that may repeat rows is not resolved")
        case _:
            index_property = Unknown()
    return index_property


@guarantee(
    guarantee_id="SUB-0008",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=_ROW_INDEPENDENT_PROPERTIES,
    precondition=lambda context: _filters_rows(context),
)
def subscript_filtered_row_independent_property(context: GuaranteeCalculationContext) -> Any:
    """A boolean mask or a slice keeps some of the rows, which keeps the dtypes and the type of the frame."""
    prop = context.state.property_resolver.get_property(
        node=_get_subscripted_frame(context), property=context.property_name, column_name=context.target_column
    )
    return prop


@guarantee(
    guarantee_id="SUB-0009",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("hasna",),
    precondition=lambda context: _filters_rows(context),
)
def subscript_filtered_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    A boolean mask or a slice keeps some of the rows, which cannot introduce missing values into a column without them.
    Whether the rows with missing values remain depends on the data.
    """
    frame = _get_subscripted_frame(context)
    # TODO: Some calculations return NumPy booleans, so the value is converted before comparing it by identity (#76).
    has_missing_values = bool(
        context.state.property_resolver.get_property(node=frame, property="hasna", column_name=context.target_column)
    )
    if has_missing_values is False:
        # Removing rows cannot introduce missing values.
        return False
    raise GuaranteeNotDerivableError(
        context, reason="A boolean mask or a slice keeps the rows that it selects, which depend on the data"
    )


# TODO: Calculate the counts after a mask on the target column alone, like `DataFrame.query` does (DF-0062) (#101).
@non_derivable_guarantee(
    guarantee_id="SUB-0010",
    api_endpoint=_SUBSCRIPT_ENDPOINT,
    applies_to=("*",),
    applies_not_to=(*_EXCLUDED_PROPERTIES, *_ROW_INDEPENDENT_PROPERTIES, "hasna"),
    precondition=lambda context: _filters_rows(context),
    reason="A boolean mask or a slice keeps the rows that it selects, whose values depend on the data",
)
def subscript_filtered_statistics() -> None:
    """Which values remain depends on the data, so the statistics and correlations of the columns are not derivable."""


def _get_subscripted_frame(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    """Returns the frame that a subscript selects from: `df` for `df[key]`, `df.loc[key]`, and `df.iloc[key]`."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frame = kwargs.get_node(keyword="self", node_type=nodes.NodeNG)
    is_indexer = isinstance(frame, nodes.Attribute) and frame.attrname in (_LOC_INDEXER, _ILOC_INDEXER)
    if is_indexer:
        return frame.expr
    return frame


def _filters_rows(context: GuaranteeCalculationContext) -> bool:
    """
    Tests whether a subscript (`df[key]`) is syntactically a boolean mask or a slice, which keeps only some of the rows.
    Other keys (e.g., column labels) keep every row; keys that are not recognized are treated as such.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    key = kwargs.get_node(keyword="slice")
    is_row_filter = is_mask_or_slice(context, node=key) or _is_boolean_list(context, node=key)
    return is_row_filter


def _is_boolean_list(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> bool:
    value = node
    if isinstance(value, nodes.Name):
        value = context.state.data_tracer.resolve_to_assigned_value_node(value)
    if not isinstance(value, nodes.List | nodes.Tuple) or len(value.elts) == 0:
        # Only a non-empty literal list can be recognized as a mask.
        return False
    is_mask = all(isinstance(element, nodes.Const) and isinstance(element.value, bool) for element in value.elts)
    return is_mask


def _get_subscript_selection(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG, key: nodes.NodeNG) -> _Selection:
    """
    `df[key]` selects columns by label, or rows by a boolean mask or a slice. For a Series, it selects rows by index
    entry, which a list of entries may repeat.
    """
    value = _resolve_name(context, node=key)
    if isinstance(value, nodes.Const):
        # A column of a DataFrame, or a single value of a Series (whose index is irrelevant).
        return _Selection.ALL_ROWS
    if is_mask_or_slice(context, node=key):
        # A boolean mask or a slice selects rows.
        return _Selection.SOME_ROWS
    if isinstance(value, nodes.List | nodes.Tuple):
        selection = _get_list_selection(context, frame=frame, elements=value.elts)
        return selection
    if _is_dataframe(context, frame=frame):
        # A DataFrame key selects columns, or rows by a mask, so the index is a subset either way.
        return _Selection.SOME_ROWS
    # A Series may select repeated index entries.
    return _Selection.UNKNOWN


def _get_list_selection(
    context: GuaranteeCalculationContext, *, frame: nodes.NodeNG, elements: list[nodes.NodeNG]
) -> _Selection:
    """A list of column labels selects columns; distinct index entries (of a Series) select a subset of its rows."""
    values = [_resolve_name(context, node=element) for element in elements]
    if not all(isinstance(value, nodes.Const) for value in values):
        # Computed keys are not resolved.
        return _Selection.UNKNOWN
    keys = [value.value for value in values]
    if all(isinstance(key, bool) for key in keys):
        # A boolean list is a mask of the rows.
        return _Selection.SOME_ROWS
    columns = list(context.state.property_resolver.get_property(node=frame, property="columns"))
    if len(keys) > 0 and all(key in columns for key in keys):
        # Column labels select columns.
        return _Selection.ALL_ROWS
    if len(set(keys)) == len(keys):
        # Distinct index entries select distinct rows (pandas raises for absent ones).
        return _Selection.SOME_ROWS
    # Repeated index entries repeat rows.
    return _Selection.UNKNOWN


def _get_indexer_selection(context: GuaranteeCalculationContext, *, indexer: str, key: nodes.NodeNG) -> _Selection:
    """
    `df.loc[rows, columns]` and `df.iloc[rows, columns]` select rows by the first key: every row for `:`, a subset for a
    mask, a slice, or distinct index entries (positions). A single entry (position) selects one row, which is a Series
    indexed by the columns.
    """
    row_key = key.elts[0] if isinstance(key, nodes.Tuple) else key
    is_full_slice = (
        isinstance(row_key, nodes.Slice) and row_key.lower is None and row_key.upper is None and row_key.step is None
    )
    if is_full_slice:
        # `:` selects every row.
        return _Selection.ALL_ROWS
    value = _resolve_name(context, node=row_key)
    is_mask = is_mask_or_slice(context, node=row_key)
    if is_mask and (indexer == _LOC_INDEXER or isinstance(value, nodes.Slice)):
        # `iloc` does not accept a boolean Series, so only its slices are recognized.
        return _Selection.SOME_ROWS
    if not isinstance(value, nodes.List | nodes.Tuple):
        # A single row, or a computed key.
        return _Selection.UNKNOWN
    values = [_resolve_name(context, node=element) for element in value.elts]
    if not all(isinstance(element, nodes.Const) for element in values):
        # Computed index entries (positions) are not resolved.
        return _Selection.UNKNOWN
    keys = [element.value for element in values]
    is_distinct = len(set(keys)) == len(keys)
    selection = _Selection.SOME_ROWS if is_distinct else _Selection.UNKNOWN
    return selection


def _is_dataframe(context: GuaranteeCalculationContext, *, frame: nodes.NodeNG) -> bool:
    """A frame with several columns is a DataFrame; Dille models a Series as a frame with a single column."""
    column_count = context.state.property_resolver.get_property(node=frame, property="column_count", prop_type=int)
    is_dataframe = column_count > 1
    return is_dataframe


def _resolve_name(context: GuaranteeCalculationContext, *, node: nodes.NodeNG) -> nodes.NodeNG:
    """Resolves a name to its assigned value; other nodes, and names without a value, are returned as they are."""
    if not isinstance(node, nodes.Name):
        return node
    value = context.state.data_tracer.resolve_to_assigned_value_node(node)
    if value is None:
        # A name without an assigned value is kept, so it is not recognized as a literal.
        return node
    return value
