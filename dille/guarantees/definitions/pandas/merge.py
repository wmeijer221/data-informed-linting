"""
Guarantees of `pandas.merge` and `DataFrame.merge`, which join the rows of two frames: on key columns (`on`, or
`left_on` and `right_on`), on their indexes (`left_index` and `right_index`), or on every pair of rows (`how="cross"`).

- The columns follow from the arguments: the left columns and then the right columns, where a key that both sides share
  appears once (it is coalesced) and other labels that occur on both sides get `suffixes`.
- Merging on a single key pairs every left row with every right row that has the same key (missing keys match each
  other). The rows and the key column follow from the `value_counts` of the keys and `how`: the rows of a side without
  a match are kept by a left (right) or outer join, with missing values in the columns of the other side. The other
  columns of a side keep their statistics if every row of that side appears exactly once. Several keys need the joint
  counts of the keys, which are not known.
- Merging on the indexes aligns the rows like `DataFrame.join`, which `index_lineage` describes.
- Mixing a key column on one side with the index on the other is not supported.

NOTE: Under the sampling design decision, the statistics of a sample describe its population, so the key counts of a
sample are unknown. The key counts are only used when they add up to the number of rows of their frame.
"""

from collections.abc import Hashable
from dataclasses import asdict, dataclass
from enum import Enum, auto
from typing import Any

import astroid.nodes as nodes
import pandas

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import argument_equals
from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_NAME,
    INDEX_PROPERTIES,
    Alignment,
    Unknown,
    align_indexes,
    get_origin,
    resolve_sized_index,
)
from dille.guarantees.calculators.index_lineage_helpers import calculate_aligned_column_property, fresh_index_property
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import get_method_endpoints
from dille.guarantees.definitions.pandas.core.index_util import get_joined_index_name
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_MERGE_ENDPOINTS = ("pandas.merge", *get_method_endpoints(method="merge"))
_LEFT = "left"
_RIGHT = "right"
_SIDES = (_LEFT, _RIGHT)
_INDICATOR_COLUMN = "_merge"
_HOWS = ("inner", "left", "right", "outer", "cross")


class _MergeKind(Enum):
    """How a merge pairs the rows of its two frames."""

    KEY_COLUMNS = auto()
    INDEX = auto()
    MIXED = auto()
    CROSS = auto()


@dataclass(frozen=True)
class _ResultColumn:
    """A column of the merged frame: the side and the column it comes from, or the key that both sides share."""

    side: str | None
    source: Hashable
    is_shared_key: bool


@dataclass(frozen=True)
class _MergeArguments:
    """The literal arguments that determine the columns of a merge, named as `pandas.merge` names them."""

    how: str
    on: Hashable | list[Hashable] | None
    left_on: Hashable | list[Hashable] | None
    right_on: Hashable | list[Hashable] | None
    left_index: bool
    right_index: bool
    suffixes: tuple[str | None, str | None]
    indicator: bool | str


@dataclass(frozen=True)
class _KeyCounts:
    """The key column of each side, its `value_counts`, and the number of rows with a missing key."""

    left_key: Hashable
    right_key: Hashable
    left: dict[Any, int]
    right: dict[Any, int]
    left_missing: int
    right_missing: int


@multi_guarantee(
    guarantee_id="PD-0030",
    api_endpoints=_MERGE_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def merge_columns(context: GuaranteeCalculationContext) -> Any:
    """The columns follow from the columns of both frames and the arguments only."""
    columns = list(_get_result_columns(context))
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_guarantee(
    guarantee_id="PD-0031",
    api_endpoints=_MERGE_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def merge_rows(context: GuaranteeCalculationContext) -> Any:
    """
    A merge on a single key has `sum(l[k] * r[k])` rows for an inner join, where `l` and `r` count every key on both
    sides, plus `l[k]` (or `r[k]`) for every key without a match on a side that the join keeps. A merge on the indexes
    aligns the rows (see `index_lineage`), and a cross join pairs every left row with every right row.
    """
    row_count = _calculate_merge_row_count(context)
    if context.property_name == "row_count":
        return row_count
    column_count = len(_get_result_columns(context))
    shape = (row_count, column_count)
    return shape


@multi_guarantee(
    guarantee_id="PD-0032",
    api_endpoints=_MERGE_ENDPOINTS,
    applies_to=("nunique", "value_counts", "hasna"),
)
def merge_column_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    A shared key column holds the keys of the rows that the merge keeps, which follow from the key counts. Another
    column keeps the statistics of its side if every row of that side appears exactly once: every row matches at most
    one row of the other side, and has a match unless the join keeps the rows of its side. Missing values are added for
    the kept rows of the other side that have no match.
    """
    columns = _get_result_columns(context)
    if context.target_column not in columns:
        raise KeyError(f"Column {context.target_column!r} is not part of the merged result")
    column = columns[context.target_column]
    if column.side is None and not column.is_shared_key:
        raise GuaranteeNotImplementedError("The statistics of the indicator column are not calculated")
    kind = _get_merge_kind(context)
    if kind == _MergeKind.MIXED:
        raise GuaranteeNotImplementedError("Merging a key column on one side with the index on the other is not supported")
    if kind == _MergeKind.INDEX:
        prop = _calculate_index_merge_statistic(context, column=column)
        return prop
    if kind == _MergeKind.CROSS:
        prop = _calculate_cross_join_statistic(context, column=column)
        return prop
    prop = _calculate_key_merge_statistic(context, column=column)
    return prop


@multi_non_derivable_guarantee(
    guarantee_id="PD-0033",
    api_endpoints=_MERGE_ENDPOINTS,
    applies_to=("spearman",),
    reason="Joining repeats or drops rows by key matches, so correlations depend on the joint distribution of keys and values",
)
def merge_spearman() -> None:
    """Columns of different sides are paired by key, and the rows of a side are repeated by the number of matches."""


@multi_guarantee(
    guarantee_id="PD-0027",
    api_endpoints=_MERGE_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def merge_index(context: GuaranteeCalculationContext) -> Any:
    """
    Merging on key columns (or a cross join) gives a new default index. Merging on the indexes of both sides aligns the
    rows like a join (see `align_indexes`), and keeps a name that both indexes share (see `get_joined_index_name`).
    Merging a key column on one side with the index on the other gives an index that is not resolved.
    """
    kind = _get_merge_kind(context)
    if kind in (_MergeKind.KEY_COLUMNS, _MergeKind.CROSS):
        index_property = fresh_index_property(context)
        return index_property
    if kind == _MergeKind.MIXED and context.property_name == INDEX_NAME:
        raise GuaranteeNotImplementedError("The index of a merge on a key column and an index is not resolved")
    if kind == _MergeKind.MIXED:
        lineage = Unknown()
        return lineage
    if context.property_name == INDEX_NAME:
        kwargs = context.state.node_kwarg_resolver.get(context.node)
        description = f"{kwargs.get_const(keyword='how')} merge"
        name = get_joined_index_name(context, frames=_get_merge_sides(context), description=description)
        return name
    alignment = _get_index_merge_alignment(context)
    lineage = alignment.lineage
    return lineage


def _get_merge_kind(context: GuaranteeCalculationContext) -> _MergeKind:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    how = kwargs.get_const(keyword="how")
    if how not in _HOWS:
        raise ValueError(f"pandas.merge does not support how={how!r}")
    if how == "cross":
        # A cross join has no keys.
        return _MergeKind.CROSS
    left_index = argument_equals(kwargs, keyword="left_index", expected=True)
    right_index = argument_equals(kwargs, keyword="right_index", expected=True)
    if left_index and right_index:
        # Both sides are joined on their indexes.
        return _MergeKind.INDEX
    if left_index or right_index:
        # A key column on one side is joined with the index on the other.
        return _MergeKind.MIXED
    # Both sides are joined on key columns.
    return _MergeKind.KEY_COLUMNS


def _get_merge_sides(context: GuaranteeCalculationContext) -> tuple[nodes.NodeNG, nodes.NodeNG]:
    """Returns the left frame (`left`, or the frame that `DataFrame.merge` is called on) and the right frame."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    left_keyword = "left" if kwargs.has(keyword="left") else "self"
    left = kwargs.get_node(keyword=left_keyword, node_type=nodes.NodeNG)
    right = kwargs.get_node(keyword="right", node_type=nodes.NodeNG)
    sides = (left, right)
    return sides


def _get_index_merge_alignment(context: GuaranteeCalculationContext) -> Alignment:
    """Aligns the rows of a merge on the indexes of both sides, which pandas joins like `DataFrame.join`."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    how = kwargs.get_const(keyword="how")
    left, right = _get_merge_sides(context)
    indexes = [resolve_sized_index(context, node=side) for side in (left, right)]
    alignment = align_indexes(indexes, how=how, origin=get_origin(context))
    return alignment


def _calculate_merge_row_count(context: GuaranteeCalculationContext) -> int:
    """Calculates the number of rows of a merge, raising `GuaranteeNotDerivableError` if it is not derivable."""
    kind = _get_merge_kind(context)
    left, right = _get_merge_sides(context)
    if kind == _MergeKind.MIXED:
        raise GuaranteeNotImplementedError("Merging a key column on one side with the index on the other is not supported")
    if kind == _MergeKind.CROSS:
        left_rows = context.state.property_resolver.get_property(node=left, property="row_count")
        right_rows = context.state.property_resolver.get_property(node=right, property="row_count")
        row_count = left_rows * right_rows
        return row_count
    if kind == _MergeKind.INDEX:
        alignment = _get_index_merge_alignment(context)
        if alignment.row_count is None:
            raise GuaranteeNotDerivableError(context, reason="The indexes of the frames are not known to be related")
        row_count = alignment.row_count
        return row_count
    counts = _get_key_counts(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    how = kwargs.get_const(keyword="how")
    keys = _get_all_keys(counts)
    row_count = sum(_count_merged_rows(counts, key=key, how=how) for key in keys)
    row_count += _count_merged_rows_of_missing_keys(counts, how=how)
    return row_count


def _get_result_columns(context: GuaranteeCalculationContext) -> dict[Hashable, _ResultColumn]:
    """
    Maps every column of the result to its source: the left columns, then the right columns without the shared keys,
    where labels that occur on both sides get `suffixes`. The result is checked against pandas, which merges empty
    frames with the same columns and arguments (and raises for invalid arguments).
    """
    left, right = _get_merge_sides(context)
    left_columns = list(context.state.property_resolver.get_property(node=left, property="columns"))
    right_columns = list(context.state.property_resolver.get_property(node=right, property="columns"))
    arguments = _get_static_arguments(context)
    shared_keys = _get_shared_keys(context, arguments=arguments, left_columns=left_columns, right_columns=right_columns)
    kept_right_columns = [column for column in right_columns if column not in shared_keys]
    overlap = {column for column in left_columns if column in kept_right_columns}
    left_suffix, right_suffix = arguments.suffixes
    result_columns = dict()
    for column in left_columns:
        label = _add_suffix(column, suffix=left_suffix) if column in overlap else column
        result_columns[label] = _ResultColumn(side=_LEFT, source=column, is_shared_key=column in shared_keys)
    for column in kept_right_columns:
        label = _add_suffix(column, suffix=right_suffix) if column in overlap else column
        result_columns[label] = _ResultColumn(side=_RIGHT, source=column, is_shared_key=False)
    if arguments.indicator is not False:
        indicator = _INDICATOR_COLUMN if arguments.indicator is True else arguments.indicator
        result_columns[indicator] = _ResultColumn(side=None, source=indicator, is_shared_key=False)
    empty_left = pandas.DataFrame(columns=left_columns)
    empty_right = pandas.DataFrame(columns=right_columns)
    expected_columns = list(pandas.merge(empty_left, empty_right, **asdict(arguments)).columns)
    if expected_columns != list(result_columns):
        raise GuaranteeNotImplementedError(f"The columns {expected_columns!r} of this merge are not traced to their sources")
    return result_columns


def _get_static_arguments(context: GuaranteeCalculationContext) -> _MergeArguments:
    """Resolves the arguments that determine the columns of a merge, which must be literals."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    suffixes = _resolve_argument(context, kwargs=kwargs, keyword="suffixes")
    arguments = _MergeArguments(
        how=_resolve_argument(context, kwargs=kwargs, keyword="how"),
        on=_resolve_argument(context, kwargs=kwargs, keyword="on"),
        left_on=_resolve_argument(context, kwargs=kwargs, keyword="left_on"),
        right_on=_resolve_argument(context, kwargs=kwargs, keyword="right_on"),
        left_index=_resolve_argument(context, kwargs=kwargs, keyword="left_index"),
        right_index=_resolve_argument(context, kwargs=kwargs, keyword="right_index"),
        # `suffixes=None` adds no suffixes, which pandas only accepts as a pair.
        suffixes=(None, None) if suffixes is None else tuple(suffixes),
        indicator=_resolve_argument(context, kwargs=kwargs, keyword="indicator"),
    )
    return arguments


def _resolve_argument(context: GuaranteeCalculationContext, *, kwargs: EnrichedKwargs, keyword: str) -> Any:
    if kwargs.is_default_kwarg(keyword=keyword):
        value = kwargs.get_const(keyword=keyword)
        return value
    value = resolve_static_value(context.state.data_tracer, node=kwargs.get_node(keyword=keyword))
    return value


def _get_shared_keys(
    context: GuaranteeCalculationContext, *, arguments: _MergeArguments, left_columns: list[Any], right_columns: list[Any]
) -> list[Hashable]:
    """
    The keys that both sides share appear once in the result: every key of `on` (by default, the columns that both
    sides have), and the keys of `left_on` and `right_on` that have the same label.
    """
    if arguments.how == "cross" or arguments.left_index is True or arguments.right_index is True:
        # Only key columns on both sides are shared.
        return list()
    left_keys, right_keys = _get_key_columns(arguments, left_columns=left_columns, right_columns=right_columns)
    shared_keys = [left_key for left_key, right_key in zip(left_keys, right_keys) if left_key == right_key]
    return shared_keys


def _get_key_columns(
    arguments: _MergeArguments, *, left_columns: list[Any], right_columns: list[Any]
) -> tuple[list[Hashable], list[Hashable]]:
    on = arguments.on
    if on is not None:
        keys = on if isinstance(on, list | tuple) else [on]
        key_columns = (list(keys), list(keys))
        return key_columns
    left_on = arguments.left_on
    right_on = arguments.right_on
    if left_on is None and right_on is None:
        # pandas merges on the columns that both sides have.
        common_columns = [column for column in left_columns if column in right_columns]
        key_columns = (common_columns, common_columns)
        return key_columns
    left_keys = list(left_on) if isinstance(left_on, list | tuple) else [left_on]
    right_keys = list(right_on) if isinstance(right_on, list | tuple) else [right_on]
    key_columns = (left_keys, right_keys)
    return key_columns


def _add_suffix(column: Hashable, *, suffix: str | None) -> Hashable:
    if suffix is None:
        return column
    label = f"{column}{suffix}"
    return label


def _get_key_counts(context: GuaranteeCalculationContext) -> _KeyCounts:
    """
    Resolves the counts of the only key of each side. Several keys need joint counts, which are not known. The counts
    must add up to the number of rows, which the statistics of a sample do not (see the module docstring).
    """
    left, right = _get_merge_sides(context)
    left_columns = list(context.state.property_resolver.get_property(node=left, property="columns"))
    right_columns = list(context.state.property_resolver.get_property(node=right, property="columns"))
    arguments = _get_static_arguments(context)
    left_keys, right_keys = _get_key_columns(arguments, left_columns=left_columns, right_columns=right_columns)
    if len(left_keys) != 1 or len(right_keys) != 1:
        raise GuaranteeNotDerivableError(context, reason="Merging on several keys depends on the joint counts of the keys")
    counts = dict()
    missing = dict()
    for side, data, key in [(_LEFT, left, left_keys[0]), (_RIGHT, right, right_keys[0])]:
        key_counts = get_value_counts_dict(context, node=data, column=key)
        row_count = context.state.property_resolver.get_property(node=data, property="row_count")
        hasna = context.state.property_resolver.get_property(node=data, property="hasna", column_name=key)
        missing_count = row_count - sum(key_counts.values())
        is_consistent = missing_count >= 0 and (missing_count > 0) == bool(hasna)
        if not is_consistent:
            raise GuaranteeNotDerivableError(
                context, reason=f"The key counts of the {side} frame do not add up to its rows (e.g., because it is a sample)"
            )
        counts[side] = key_counts
        missing[side] = missing_count
    key_counts = _KeyCounts(
        left_key=left_keys[0],
        right_key=right_keys[0],
        left=counts[_LEFT],
        right=counts[_RIGHT],
        left_missing=missing[_LEFT],
        right_missing=missing[_RIGHT],
    )
    return key_counts


def _get_all_keys(counts: _KeyCounts) -> list[Any]:
    keys = list(counts.left)
    keys.extend(key for key in counts.right if key not in counts.left)
    return keys


def _keeps_unmatched(how: str, *, side: str) -> bool:
    """Tests whether a join keeps the rows of a side that have no match on the other side."""
    keeps_rows = how == "outer" or how == side
    return keeps_rows


def _count_merged_rows(counts: _KeyCounts, *, key: Any, how: str) -> int:
    """Counts the rows of the result with a key: every pair of matching rows, or the unmatched rows that are kept."""
    left_count = counts.left.get(key, 0)
    right_count = counts.right.get(key, 0)
    row_count = _count_pairs(left_count, right_count, how=how)
    return row_count


def _count_merged_rows_of_missing_keys(counts: _KeyCounts, *, how: str) -> int:
    """Missing keys match each other in pandas merges."""
    row_count = _count_pairs(counts.left_missing, counts.right_missing, how=how)
    return row_count


def _count_pairs(left_count: int, right_count: int, *, how: str) -> int:
    if left_count > 0 and right_count > 0:
        row_count = left_count * right_count
        return row_count
    row_count = 0
    if left_count > 0 and _keeps_unmatched(how, side=_LEFT):
        row_count = left_count
    if right_count > 0 and _keeps_unmatched(how, side=_RIGHT):
        row_count = right_count
    return row_count


def _calculate_key_merge_statistic(context: GuaranteeCalculationContext, *, column: _ResultColumn) -> Any:
    counts = _get_key_counts(context)
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    how = kwargs.get_const(keyword="how")
    if column.is_shared_key:
        prop = _calculate_shared_key_statistic(context, counts=counts, how=how)
        return prop
    side = column.side
    other = _RIGHT if side == _LEFT else _LEFT
    own_counts, own_missing = _get_side_counts(counts, side=side)
    other_counts, other_missing = _get_side_counts(counts, side=other)
    multiplicities = _get_multiplicities(own_counts, own_missing, other_counts, other_missing, how=how, side=side)
    added_rows = _count_unmatched_other_rows(own_counts, own_missing, other_counts, other_missing, how=how, other=other)
    left, right = _get_merge_sides(context)
    data = left if side == _LEFT else right
    own_key = counts.left_key if side == _LEFT else counts.right_key
    if column.source == own_key:
        prop = _calculate_side_key_statistic(
            context, own_counts=own_counts, multiplicities=multiplicities, added_rows=added_rows
        )
        return prop
    keeps_rows_once = all(multiplicity == 1 for multiplicity in multiplicities.values())
    if context.property_name != "hasna" and keeps_rows_once:
        # Every row of the side appears exactly once; added rows are missing values, which are not counted.
        prop = context.state.property_resolver.get_property(
            node=data, property=context.property_name, column_name=column.source
        )
        return prop
    if context.property_name != "hasna":
        raise GuaranteeNotDerivableError(
            context,
            reason="The rows of this side are repeated or dropped depending on their keys, which pair with other values",
        )
    input_hasna = context.state.property_resolver.get_property(node=data, property="hasna", column_name=column.source)
    if added_rows > 0:
        # The kept rows of the other side without a match have missing values in this column.
        return True
    if not input_hasna:
        # Repeating or dropping rows cannot introduce missing values.
        return False
    keeps_every_row = all(multiplicity >= 1 for multiplicity in multiplicities.values())
    if keeps_every_row:
        # Every row of the side, including those with missing values, appears.
        return True
    raise GuaranteeNotDerivableError(context, reason="Whether the rows with missing values are dropped depends on their keys")


def _calculate_shared_key_statistic(context: GuaranteeCalculationContext, *, counts: _KeyCounts, how: str) -> Any:
    """A shared key column holds the key of every row of the result."""
    key_counts = dict()
    for key in _get_all_keys(counts):
        row_count = _count_merged_rows(counts, key=key, how=how)
        if row_count > 0:
            key_counts[key] = row_count
    missing_count = _count_merged_rows_of_missing_keys(counts, how=how)
    match context.property_name:
        case "hasna":
            prop = missing_count > 0
        case "nunique":
            prop = len(key_counts)
        case _:
            # `sorted` is stable, so keys with equal counts keep their order.
            prop = dict(sorted(key_counts.items(), key=lambda item: item[1], reverse=True))
    return prop


def _calculate_side_key_statistic(
    context: GuaranteeCalculationContext, *, own_counts: dict[Any, int], multiplicities: dict[Any, int], added_rows: int
) -> Any:
    """
    The key column of one side (which the other side does not share) holds the key of every kept row of that side, and
    is missing in the kept rows of the other side without a match.
    """
    key_counts = dict()
    for key, count in own_counts.items():
        if multiplicities[key] > 0:
            key_counts[key] = count * multiplicities[key]
    missing_count = added_rows + (multiplicities[None] if None in multiplicities else 0)
    match context.property_name:
        case "hasna":
            prop = missing_count > 0
        case "nunique":
            prop = len(key_counts)
        case _:
            # `sorted` is stable, so keys with equal counts keep their order.
            prop = dict(sorted(key_counts.items(), key=lambda item: item[1], reverse=True))
    return prop


def _get_side_counts(counts: _KeyCounts, *, side: str) -> tuple[dict[Any, int], int]:
    if side == _LEFT:
        side_counts = (counts.left, counts.left_missing)
        return side_counts
    side_counts = (counts.right, counts.right_missing)
    return side_counts


def _get_multiplicities(
    own_counts: dict[Any, int],
    own_missing: int,
    other_counts: dict[Any, int],
    other_missing: int,
    *,
    how: str,
    side: str,
) -> dict[Any, int]:
    """
    Calculates how often the rows of a side with every key appear in the result (`None` stands for a missing key): once
    per matching row of the other side, or once (zero times) if a join that keeps (drops) unmatched rows has no match.
    """
    keeps_unmatched = _keeps_unmatched(how, side=side)
    unmatched_multiplicity = 1 if keeps_unmatched else 0
    multiplicities = dict()
    for key in own_counts:
        matches = other_counts.get(key, 0)
        multiplicities[key] = matches if matches > 0 else unmatched_multiplicity
    if own_missing > 0:
        multiplicities[None] = other_missing if other_missing > 0 else unmatched_multiplicity
    return multiplicities


def _count_unmatched_other_rows(
    own_counts: dict[Any, int],
    own_missing: int,
    other_counts: dict[Any, int],
    other_missing: int,
    *,
    how: str,
    other: str,
) -> int:
    """Counts the rows of the other side without a match that the join keeps, which are missing in this side's columns."""
    if not _keeps_unmatched(how, side=other):
        # The join drops the unmatched rows of the other side.
        return 0
    row_count = sum(count for key, count in other_counts.items() if own_counts.get(key, 0) == 0)
    if own_missing == 0:
        row_count += other_missing
    return row_count


def _calculate_index_merge_statistic(context: GuaranteeCalculationContext, *, column: _ResultColumn) -> Any:
    """A merge on the indexes relates the rows of each side to the result like a join (see `index_lineage`)."""
    alignment = _get_index_merge_alignment(context)
    left, right = _get_merge_sides(context)
    side_idx = _SIDES.index(column.side)
    data = (left, right)[side_idx]
    prop = calculate_aligned_column_property(context, data=data, column=column.source, mapping=alignment.inputs[side_idx])
    return prop


def _calculate_cross_join_statistic(context: GuaranteeCalculationContext, *, column: _ResultColumn) -> Any:
    """A cross join repeats every row of a side once per row of the other side."""
    left, right = _get_merge_sides(context)
    data, other = (left, right) if column.side == _LEFT else (right, left)
    other_rows = context.state.property_resolver.get_property(node=other, property="row_count")
    prop = context.state.property_resolver.get_property(node=data, property=context.property_name, column_name=column.source)
    if other_rows == 0:
        empty_prop = dict(hasna=False, nunique=0, value_counts=dict())[context.property_name]
        return empty_prop
    if context.property_name != "value_counts":
        return prop
    repeated_counts = {value: count * other_rows for value, count in dict(prop).items()}
    return repeated_counts
