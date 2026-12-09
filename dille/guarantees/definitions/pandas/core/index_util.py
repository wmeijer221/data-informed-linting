"""
Logic that the guarantees of the index properties (`index_lineage` and `index_name`, see
`dille.guarantees.calculators.index_lineage`) of several pandas operations share: the index of the DataFrame and Series
constructors, and the name of an index that joins the indexes of several frames.
"""

from collections.abc import Hashable, Sequence
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import (
    INDEX_LINEAGE,
    INDEX_NAME,
    IndexLineage,
    NoIndex,
    Range,
    SameAs,
    Unknown,
    get_origin,
    is_index_attribute,
    resolve_index_lineage,
    resolve_index_name,
)
from dille.guarantees.calculators.index_lineage_helpers import get_fresh_range
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError


def calculate_constructor_index_property(context: GuaranteeCalculationContext, *, is_series: bool) -> Any:
    """
    Calculates the `index_lineage` or `index_name` of a frame that the DataFrame (or Series) constructor builds. It takes
    its index from `index` when it is given: data with an index (a DataFrame or Series) is reindexed to it, and data
    without an index is indexed by it. Otherwise, it keeps the index of data with an index, and gets a new default index
    for data without an index (an array, or literal data).
    """
    if context.property_name not in (INDEX_LINEAGE, INDEX_NAME):
        raise ValueError(f"{context.property_name!r} is not an index property")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if is_given(kwargs, keyword="index"):
        index_property = _calculate_index_argument_property(context, kwargs=kwargs)
        return index_property
    if not is_given(kwargs, keyword="data"):
        raise GuaranteeNotImplementedError("The index of an empty frame is not resolved")
    data_value = kwargs.get_value(keyword="data")
    literal_length = _get_literal_length(data_value, is_series=is_series)
    if literal_length is not None and context.property_name == INDEX_NAME:
        # Literal data gets a default index, which has no name.
        return None
    if literal_length is not None:
        lineage = Range(length=literal_length)
        return lineage
    if isinstance(data_value, nodes.Const | nodes.Dict | nodes.Set):
        raise GuaranteeNotImplementedError("The index of a scalar, a set, or a dict of data is not resolved")
    data = kwargs.get_node(keyword="data", node_type=nodes.NodeNG)
    data_lineage = resolve_index_lineage(context, node=data)
    has_index = not isinstance(data_lineage, NoIndex)
    if has_index and context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=data)
        return name
    if has_index:
        # Data with an index keeps it; unknown data may also be an array, but then its index is unknown too.
        return data_lineage
    if context.property_name == INDEX_NAME:
        # Data without an index gets a default index, which has no name.
        return None
    lineage = get_fresh_range(context)
    return lineage


def _get_literal_index_entries(context: GuaranteeCalculationContext) -> list[Hashable] | None:
    """
    Resolves the literal `index` of the constructor call: a list or tuple of constants that are unique and not missing,
    so that it is a tracked index. Returns `None` for other indexes (e.g., computed, duplicate, or missing entries).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    if not is_given(kwargs, keyword="index"):
        # Without `index`, the index is not literal.
        return None
    index_value = kwargs.get_value(keyword="index")
    is_literal = isinstance(index_value, nodes.List | nodes.Tuple) and all(
        isinstance(entry, nodes.Const) for entry in index_value.elts
    )
    if not is_literal:
        # Computed entries are not literal.
        return None
    entries = [entry.value for entry in index_value.elts]
    has_missing_entries = any(entry is None or entry != entry for entry in entries)
    if has_missing_entries or len(set(entries)) != len(entries):
        # Duplicate or missing entries do not form a tracked index.
        return None
    return entries


def get_joined_index_name(
    context: GuaranteeCalculationContext, *, frames: Sequence[nodes.NodeNG], description: str
) -> Hashable | None:
    """
    Resolves the name of an index that joins the indexes of several frames (e.g., in a join, or in column-wise
    concatenation). pandas names it after the left index, the right index, or neither, depending on whether the indexes
    are equal and sorted (e.g., a right join of unsorted indexes keeps the right name, unless the indexes are equal).
    The order of the index entries is not known, so the name is only derivable if every frame has the same name.
    """
    names = [resolve_index_name(context, node=frame) for frame in frames]
    if any(name != names[0] for name in names):
        raise GuaranteeNotDerivableError(
            context,
            reason=f"The name of an index that joins differently named indexes ({description}) depends on their entries' order",
        )
    name = names[0]
    return name


def get_stacked_index_name(context: GuaranteeCalculationContext, *, frames: Sequence[nodes.NodeNG]) -> Hashable | None:
    """Row-wise concatenation stacks the indexes, and keeps a name that they share; pandas drops names that differ."""
    names = [resolve_index_name(context, node=frame) for frame in frames]
    if any(name != names[0] for name in names):
        # pandas drops names that differ.
        return None
    shared_name = names[0]
    return shared_name


def _calculate_index_argument_property(context: GuaranteeCalculationContext, *, kwargs: EnrichedKwargs) -> Any:
    """
    The index is the given `index`: the index of a traced frame (`X.index`), or a literal list of entries. pandas raises
    if its length differs from the number of rows of data without an index, and reindexes data with an index.
    """
    index_value = kwargs.get_value(keyword="index")
    if is_index_attribute(index_value) and context.property_name == INDEX_NAME:
        name = resolve_index_name(context, node=index_value.expr)
        return name
    if is_index_attribute(index_value):
        lineage = resolve_index_lineage(context, node=index_value.expr)
        return lineage
    if not isinstance(index_value, nodes.List | nodes.Tuple):
        raise GuaranteeNotImplementedError(f"The index `index={index_value.as_string()}` is not resolved")
    if context.property_name == INDEX_NAME:
        # A list of entries has no name.
        return None
    lineage = _get_literal_index_lineage(context)
    return lineage


def _get_literal_index_lineage(context: GuaranteeCalculationContext) -> IndexLineage:
    """A literal index is tracked if its entries are unique and not missing; it is a default index if they count up."""
    entries = _get_literal_index_entries(context)
    if entries is None:
        lineage = Unknown()
        return lineage
    counts_up = all(type(entry) is int and entry == position for position, entry in enumerate(entries))
    if counts_up:
        lineage = Range(length=len(entries))
        return lineage
    lineage = SameAs(origin=get_origin(context))
    return lineage


def _get_literal_length(data: nodes.NodeNG, *, is_series: bool) -> int | None:
    """
    Returns the number of rows of literal data that gets a default index: a list or tuple (of literal rows, for a
    DataFrame), a scalar (for a Series), or a dict of literal columns of equal length (for a DataFrame). Other data
    (e.g., a list of Series, whose names become the index) returns `None`.
    """
    if is_series and isinstance(data, nodes.List | nodes.Tuple):
        length = len(data.elts)
        return length
    if is_series and isinstance(data, nodes.Const):
        # A scalar without an index gives a single row.
        return 1
    if is_series:
        # The keys of a dict, and the index of other data, are not literal.
        return None
    if isinstance(data, nodes.List | nodes.Tuple):
        has_literal_rows = all(isinstance(row, nodes.Const | nodes.List | nodes.Tuple | nodes.Dict) for row in data.elts)
        length = len(data.elts) if has_literal_rows else None
        return length
    if not isinstance(data, nodes.Dict):
        # Only literal containers have a literal length.
        return None
    column_lengths = {len(column.elts) for _, column in data.items if isinstance(column, nodes.List | nodes.Tuple)}
    has_literal_columns = all(isinstance(column, nodes.List | nodes.Tuple) for _, column in data.items)
    if not has_literal_columns or len(column_lengths) != 1:
        # Columns of other types (e.g., Series) are aligned on their index.
        return None
    length = column_lengths.pop()
    return length
