"""
Guarantees of `DataFrame.join`, which joins the rows of another frame (or a named Series) on its index: either on the
index of the frame it is called on, or on a key column of that frame (`on`).

- The columns follow from the arguments: the columns of the frame, then those of the other frame, where labels that
  occur on both sides get `lsuffix` and `rsuffix` (pandas raises without them).
- Joining on the indexes aligns the rows, which is derivable when the indexes of both frames are related (e.g.,
  `df.join(pandas.get_dummies(df["x"]))`, see `index_lineage`). A left join keeps the rows of the frame as they are,
  provided that the index of the other frame is tracked (and thus unique).
- Joining on a key column (`on`) behaves like a left merge on the index of the other frame: if it is unique, every row
  of the frame appears exactly once. Which rows of the other frame match depends on the key values and the index.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes
import pandas

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Alignment,
    JoinHow,
    RowMapping,
    TrackedIndex,
    Unknown,
    align_indexes,
    get_origin,
    resolve_index_name,
    resolve_sized_index,
)
from dille.guarantees.calculators.index_lineage_helpers import calculate_aligned_column_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.definitions.pandas.core.index_util import get_joined_index_name
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns

_JOIN_ENDPOINTS = get_method_endpoints(method="join")
_HOWS = ("left", "right", "inner", "outer")
_BIJECTION = RowMapping(is_injective=True, is_surjective=True)
_UNKNOWN_MAPPING = RowMapping(is_injective=None, is_surjective=None)


@multi_guarantee(
    guarantee_id="DF-0072",
    api_endpoints=_JOIN_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def dataframe_join_columns(context: GuaranteeCalculationContext) -> Any:
    """The columns follow from the columns of both frames and the arguments only."""
    columns = list(_get_result_columns(context))
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_guarantee(
    guarantee_id="DF-0073",
    api_endpoints=_JOIN_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def dataframe_join_rows(context: GuaranteeCalculationContext) -> Any:
    """The rows follow from how the indexes of both frames relate (see `index_lineage`)."""
    alignment = _get_join_alignment(context)
    if alignment.row_count is None:
        raise GuaranteeNotDerivableError(context, reason="The indexes of the frames are not known to be related")
    row_count = alignment.row_count
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, len(_get_result_columns(context)))
    return shape


@multi_guarantee(
    guarantee_id="DF-0105",
    api_endpoints=_JOIN_ENDPOINTS,
    applies_to=("nunique", "value_counts", "hasna"),
)
def dataframe_join_column_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    A column keeps its statistics if the result has exactly the rows of its frame; if the result only adds rows, its
    values are kept, and the added rows are missing values. Otherwise, the statistics are not derivable, except that
    removing rows from a column without missing values cannot introduce any (see `calculate_aligned_column_property`).
    """
    alignment = _get_join_alignment(context)
    columns = _get_result_columns(context)
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the joined result")
    side_idx, source = columns[context.target_column]
    frames = _get_join_frames(context)
    prop = calculate_aligned_column_property(context, data=frames[side_idx], column=source, mapping=alignment.inputs[side_idx])
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="DF-0074",
    api_endpoints=_JOIN_ENDPOINTS,
    applies_to=("spearman",),
    reason="Joining pairs the rows of different frames by index, so correlations depend on how their rows are distributed",
)
def dataframe_join_spearman() -> None:
    """Even frames with the same index can hold unrelated rows under the same entry (cf. NA-0006)."""


@multi_guarantee(
    guarantee_id="DF-0090",
    api_endpoints=_JOIN_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_join_index(context: GuaranteeCalculationContext) -> Any:
    """
    A join on the indexes aligns the rows of both frames (see `align_indexes`), and keeps a name that both indexes share
    (see `get_joined_index_name`). A join on a key column (`on`) keeps the index of the frame it is called on, as long as
    the index of the other frame is tracked (see `_get_join_alignment`).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frames = _get_join_frames(context)
    if context.property_name == INDEX_NAME and is_given(kwargs, keyword="on"):
        name = resolve_index_name(context, node=frames[0])
        return name
    if context.property_name == INDEX_NAME:
        name = get_joined_index_name(context, frames=frames, description=f"{_get_how(kwargs)} join")
        return name
    alignment = _get_join_alignment(context)
    lineage = alignment.lineage
    return lineage


def _get_join_frames(context: GuaranteeCalculationContext) -> tuple[nodes.NodeNG, nodes.NodeNG]:
    """Returns the frame that `join` is called on and the frame (or Series) that it joins."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    other_value = kwargs.get_value(keyword="other")
    if isinstance(other_value, nodes.List | nodes.Tuple):
        raise GuaranteeNotImplementedError("Joining a list of frames is not supported")
    other = kwargs.get_node(keyword="other", node_type=nodes.NodeNG)
    frames = (get_self(context), other)
    return frames


def _get_join_alignment(context: GuaranteeCalculationContext) -> Alignment:
    """
    Aligns the rows of a join on the indexes of both frames (see `align_indexes`). A join on a key column (`on`) keeps
    every row of the frame exactly once if the index of the other frame is tracked (and thus unique), as each key matches
    at most one of its entries; which rows of the other frame match is unknown.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    how = _get_how(kwargs)
    frames = _get_join_frames(context)
    indexes = [resolve_sized_index(context, node=frame) for frame in frames]
    if not is_given(kwargs, keyword="on"):
        alignment = align_indexes(indexes, how=how, origin=get_origin(context))
        return alignment
    if how != "left":
        raise GuaranteeNotImplementedError(f"Joining on a key column with how={how!r} is not supported")
    if not isinstance(indexes[1].lineage, TrackedIndex):
        # Duplicate entries in the index of the other frame repeat the rows of the frame.
        alignment = Alignment(lineage=Unknown(), row_count=None, inputs=(_UNKNOWN_MAPPING, _UNKNOWN_MAPPING))
        return alignment
    frame = indexes[0]
    # Which rows of the other frame match, and how often, depends on the key values.
    alignment = Alignment(lineage=frame.lineage, row_count=frame.row_count, inputs=(_BIJECTION, _UNKNOWN_MAPPING))
    return alignment


def _get_how(kwargs: EnrichedKwargs) -> JoinHow:
    how = kwargs.get_const(keyword="how")
    if how not in _HOWS:
        raise GuaranteeNotImplementedError(f"DataFrame.join guarantees do not support how={how!r}")
    return how


def _get_result_columns(context: GuaranteeCalculationContext) -> dict[Hashable, tuple[int, Hashable]]:
    """
    Maps every column of the result to the frame it comes from (0 for the frame, 1 for the other) and its label there.
    The result is checked against pandas, which joins empty frames with the same columns and arguments (and raises for
    overlapping columns without suffixes).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frames = _get_join_frames(context)
    left_columns, right_columns = [
        list(context.state.property_resolver.get_property(node=frame, property="columns")) for frame in frames
    ]
    lsuffix, rsuffix = [_get_suffix(context, kwargs=kwargs, keyword=keyword) for keyword in ("lsuffix", "rsuffix")]
    overlap = {column for column in left_columns if column in right_columns}
    result_columns = dict()
    for side_idx, (columns, suffix) in enumerate([(left_columns, lsuffix), (right_columns, rsuffix)]):
        for column in columns:
            label = f"{column}{suffix}" if column in overlap else column
            result_columns[label] = (side_idx, column)
    on = None
    if is_given(kwargs, keyword="on"):
        on = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword="on"))
    empty_left = pandas.DataFrame(columns=left_columns)
    empty_right = pandas.DataFrame(columns=right_columns)
    expected = empty_left.join(empty_right, on=on, how=_get_how(kwargs), lsuffix=lsuffix, rsuffix=rsuffix)
    expected_columns = list(expected.columns)
    if expected_columns != list(result_columns):
        raise GuaranteeNotImplementedError(f"The columns {expected_columns!r} of this join are not traced to their sources")
    return result_columns


def _get_suffix(context: GuaranteeCalculationContext, *, kwargs: EnrichedKwargs, keyword: str) -> str:
    if kwargs.is_default_kwarg(keyword=keyword):
        # The default suffix is empty, which `get_const` cannot return (an empty string is an empty sequence).
        return ""
    suffix = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=keyword))
    return suffix
