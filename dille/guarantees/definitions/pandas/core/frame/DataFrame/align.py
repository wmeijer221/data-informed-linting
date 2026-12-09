"""
Guarantees of `DataFrame.align`, which conforms two frames to the same columns and index, and returns both:
`(left, right)`. It joins (`join`, by default `outer`) the column labels with `axis=1`, the indexes with `axis=0`, and
both by default (`axis=None`).

- Aligning the columns keeps every row, keeps the columns that remain, and adds all-NaN columns.
- Aligning the rows depends on how the indexes of both frames relate (see `index_lineage`). Each result only holds
  the columns of its own frame, so its correlations are kept as long as it keeps every row: added rows are missing
  values, which correlations disregard.
"""

from collections.abc import Hashable
from typing import Any

import astroid.nodes as nodes
import pandas

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Alignment,
    JoinHow,
    RowMapping,
    align_indexes,
    get_origin,
    resolve_sized_index,
)
from dille.guarantees.calculators.index_lineage_helpers import calculate_aligned_column_property, inherit_index_property
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints, get_self
from dille.guarantees.definitions.pandas.core.index_util import get_joined_index_name
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import fill_undefined_correlations, select_target_columns

_ALIGN_ENDPOINTS = get_method_endpoints(method="align")
_JOINS = ("outer", "inner", "left", "right")
_AXES = dict([(0, 0), ("index", 0), ("rows", 0), (1, 1), ("columns", 1)])
_UNSUPPORTED_OPTIONS = ("level", "method", "limit", "fill_axis", "broadcast_axis")
_BIJECTION = RowMapping(is_injective=True, is_surjective=True)


@multi_guarantee(
    guarantee_id="DF-0075",
    api_endpoints=_ALIGN_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def dataframe_align_columns(context: GuaranteeCalculationContext) -> Any:
    """Aligning the columns joins the column labels of both frames; otherwise, each result keeps its own columns."""
    columns = _get_aligned_columns(context)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_guarantee(
    guarantee_id="DF-0076",
    api_endpoints=_ALIGN_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def dataframe_align_rows(context: GuaranteeCalculationContext) -> Any:
    """The rows follow from how the indexes of both frames relate when they are aligned, and are kept otherwise."""
    _, row_count = _get_aligned_rows(context)
    if row_count is None:
        raise GuaranteeNotDerivableError(context, reason="The indexes of the frames are not known to be related")
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, len(_get_aligned_columns(context)))
    return shape


@multi_guarantee(
    guarantee_id="DF-0103",
    api_endpoints=_ALIGN_ENDPOINTS,
    applies_to=("nunique", "value_counts", "hasna"),
)
def dataframe_align_column_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    A kept column keeps its statistics if its rows are unchanged; if rows are only added, its values are kept, and the
    added rows are missing values (see `calculate_aligned_column_property`). An added column is all-NaN.
    """
    columns = _get_aligned_columns(context)
    _check_fill_value(context)
    mapping, row_count = _get_aligned_rows(context)
    if _is_added_column(context, columns=columns):
        prop = _calculate_added_column_statistic(context, row_count=row_count)
        return prop
    source, _ = _get_output_frames(context)
    prop = calculate_aligned_column_property(context, data=source, column=context.target_column, mapping=mapping)
    return prop


@multi_guarantee(
    guarantee_id="DF-0104",
    api_endpoints=_ALIGN_ENDPOINTS,
    applies_to=("spearman",),
)
def dataframe_align_spearman(context: GuaranteeCalculationContext) -> Any:
    """
    A kept column keeps its correlations as long as every row of its frame remains: added rows are missing values, which
    correlations disregard. Added columns are all-NaN, so their correlations are undefined (see
    `fill_undefined_correlations`).
    """
    columns = _get_aligned_columns(context)
    _check_fill_value(context)
    if _is_added_column(context, columns=columns):
        # A column without values has no variance, so its correlations are undefined.
        added_correlations = fill_undefined_correlations(dict(), columns=columns)
        return added_correlations
    mapping, _ = _get_aligned_rows(context)
    if mapping.is_injective is not True:
        raise GuaranteeNotDerivableError(context, reason="Which rows of the frame remain is not known")
    source, _ = _get_output_frames(context)
    correlations = context.state.property_resolver.get_property(
        node=source, property="spearman", column_name=context.target_column
    )
    aligned_correlations = fill_undefined_correlations(correlations, columns=columns)
    return aligned_correlations


@multi_guarantee(
    guarantee_id="DF-0077",
    api_endpoints=_ALIGN_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_align_index(context: GuaranteeCalculationContext) -> Any:
    """
    Aligning only the columns keeps the index of each frame. Aligning the rows gives both results the index of the row
    alignment (see `align_indexes`), with a name that both indexes share (see `get_joined_index_name`).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    source, _ = _get_output_frames(context)
    if _get_align_axis(kwargs) == 1:
        index_property = inherit_index_property(context, data=source)
        return index_property
    if context.property_name == INDEX_NAME:
        frames = (get_self(context), _get_other(context))
        name = get_joined_index_name(context, frames=frames, description=f"{_get_align_join(kwargs)} alignment")
        return name
    alignment = _get_row_alignment(context)
    lineage = alignment.lineage
    return lineage


def _get_aligned_columns(context: GuaranteeCalculationContext) -> list[Hashable]:
    """
    Calculates the columns of the requested result. Aligning the columns joins the column labels like pandas joins
    them, which is resolved by aligning empty frames with the same columns.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    _check_options(kwargs)
    source, other = _get_output_frames(context)
    source_columns = list(context.state.property_resolver.get_property(node=source, property="columns"))
    axis = _get_align_axis(kwargs)
    if axis == 0:
        return source_columns
    frames = (get_self(context), _get_other(context))
    if any(is_series_subscript(context, node=frame) for frame in frames):
        raise GuaranteeNotImplementedError("Aligning the columns of a frame with a Series is not supported")
    left_columns, right_columns = [
        list(context.state.property_resolver.get_property(node=frame, property="columns")) for frame in frames
    ]
    empty_left, empty_right = pandas.DataFrame(columns=left_columns).align(
        pandas.DataFrame(columns=right_columns), join=_get_align_join(kwargs), axis=1
    )
    aligned_columns = list(empty_left.columns)
    return aligned_columns


def _get_aligned_rows(context: GuaranteeCalculationContext) -> tuple[RowMapping, int | None]:
    """Maps the rows of the frame of the requested result to its rows, and calculates their number if it is known."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    _check_options(kwargs)
    source, _ = _get_output_frames(context)
    if _get_align_axis(kwargs) == 1:
        row_count = context.state.property_resolver.get_property(node=source, property="row_count")
        aligned_rows = (_BIJECTION, row_count)
        return aligned_rows
    alignment = _get_row_alignment(context)
    aligned_rows = (alignment.inputs[context.output_idx], alignment.row_count)
    return aligned_rows


def _get_row_alignment(context: GuaranteeCalculationContext) -> Alignment:
    """Aligns the indexes of both frames, which both results share (see `align_indexes`)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    frames = (get_self(context), _get_other(context))
    indexes = [resolve_sized_index(context, node=frame) for frame in frames]
    alignment = align_indexes(indexes, how=_get_align_join(kwargs), origin=get_origin(context))
    return alignment


def _get_align_axis(kwargs: EnrichedKwargs) -> int | None:
    """Resolves the aligned axis: 0 (rows), 1 (columns), or `None` (both)."""
    axis = kwargs.get_const(keyword="axis")
    if axis is None:
        # Both axes are aligned by default.
        return None
    if axis not in _AXES:
        raise ValueError(f"DataFrame has no axis {axis!r}")
    normalized_axis = _AXES[axis]
    return normalized_axis


def _get_align_join(kwargs: EnrichedKwargs) -> JoinHow:
    join = kwargs.get_const(keyword="join")
    if join not in _JOINS:
        raise ValueError(f"DataFrame.align does not support join={join!r}")
    return join


def _get_output_frames(context: GuaranteeCalculationContext) -> tuple[nodes.NodeNG, nodes.NodeNG]:
    """Returns the frame of the requested result (the first for `left`, the second for `right`) and the other frame."""
    if context.output_idx not in (0, 1):
        raise ValueError("The results of DataFrame.align must be unpacked into the left and the right frame")
    frames = (get_self(context), _get_other(context))
    output_frames = (frames[context.output_idx], frames[1 - context.output_idx])
    return output_frames


def _get_other(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    other = kwargs.get_node(keyword="other", node_type=nodes.NodeNG)
    return other


def _check_options(kwargs: EnrichedKwargs) -> None:
    for option in _UNSUPPORTED_OPTIONS:
        if kwargs.has(keyword=option) and is_given(kwargs, keyword=option):
            raise GuaranteeNotImplementedError(f"DataFrame.align guarantees do not support `{option}`")


def _check_fill_value(context: GuaranteeCalculationContext) -> None:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="fill_value"):
        raise GuaranteeNotImplementedError("DataFrame.align guarantees do not support `fill_value`")


def _is_added_column(context: GuaranteeCalculationContext, *, columns: list[Hashable]) -> bool:
    """Tests whether aligning the columns adds the target column to the requested result, as only the other frame has it."""
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the aligned result")
    source, _ = _get_output_frames(context)
    source_columns = list(context.state.property_resolver.get_property(node=source, property="columns"))
    is_added = context.target_column not in source_columns
    return is_added


def _calculate_added_column_statistic(context: GuaranteeCalculationContext, *, row_count: int | None) -> Any:
    """A column that only the other frame has is added as an all-NaN column."""
    match context.property_name:
        case "nunique":
            prop = 0
        case "value_counts":
            prop = dict()
        case _:
            if row_count is None:
                raise GuaranteeNotDerivableError(context, reason="Whether the added column has rows is not known")
            prop = row_count > 0
    return prop
