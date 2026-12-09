"""Guarantees of the `pandas.DataFrame` constructor, which builds a DataFrame from traced data."""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.util import get_const_sequence, is_given, is_literal
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import DATAFRAME_ENDPOINTS, inherit_relabelled_property
from dille.guarantees.definitions.pandas.core.index_util import calculate_constructor_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns


@multi_guarantee(
    guarantee_id="DF-0018",
    api_endpoints=DATAFRAME_ENDPOINTS,
    applies_to=("columns", "column_count"),
)
def dataframe_constructor_columns(context: GuaranteeCalculationContext) -> Any:
    """Calculates the `columns` or `column_count` of a DataFrame built with the `pandas.DataFrame` constructor."""
    columns = _get_columns(context)
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    target_columns = select_target_columns(context, columns)
    return target_columns


@multi_guarantee(
    guarantee_id="DF-0019",
    api_endpoints=DATAFRAME_ENDPOINTS,
    applies_to=("*",),
    applies_not_to=("columns", "column_count", "is_nd_array", *INDEX_PROPERTIES),
)
def dataframe_constructor_property(context: GuaranteeCalculationContext) -> Any:
    """
    A DataFrame built from traced data keeps its values. When it keeps the columns of the data, every property is
    inherited. Otherwise, `columns` selects the columns of a DataFrame by label, but relabels the columns of an array
    by position; the `is_nd_array` property of the data tells these apart.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_data = is_given(kwargs, keyword="data")
    if not has_data:
        # Its values must be assigned elsewhere, so the property is requested from the wrong node.
        raise ValueError("A DataFrame without data has no traced properties")
    data_value = kwargs.get_value(keyword="data")
    data_is_literal = is_literal(data_value)
    if data_is_literal:
        # TODO: A dict of traced columns can inherit the properties of every column from its value (#101).
        raise GuaranteeNotImplementedError("A DataFrame built from literal data has no traced properties")
    sets_dtype = is_given(kwargs, keyword="dtype")
    if sets_dtype:
        raise GuaranteeNotImplementedError("Casting with `dtype` can change the values")
    data = kwargs.get_node(keyword="data", node_type=nodes.NodeNG)
    traced_data_columns = context.state.property_resolver.get_property(node=data, property="columns")
    data_columns = list(traced_data_columns)
    columns = _get_columns(context)
    keeps_columns = columns == data_columns
    sets_index = is_given(kwargs, keyword="index")
    if keeps_columns and not sets_index:
        prop = inherit_property(context, data_parameter="data")
        return prop
    # Only requested when needed, as not every operation that produces data has an `is_nd_array` guarantee yet.
    data_is_nd_array = context.state.property_resolver.get_property(node=data, property="is_nd_array")
    if sets_index and not data_is_nd_array:
        raise GuaranteeNotDerivableError(
            context, reason="`index` reindexes the rows of a DataFrame or Series by label, and the index is not tracked"
        )
    if keeps_columns:
        # The index of an array is only relabelled.
        prop = inherit_property(context, data_parameter="data")
        return prop
    if context.property_name == "vif":
        raise GuaranteeNotImplementedError("vif is calculated over all columns, which are changed")
    if data_is_nd_array:
        if len(columns) != len(data_columns):
            raise ValueError(f"{len(columns)} columns were passed for data with {len(data_columns)} columns")
        sources = dict(zip(columns, data_columns))
    else:
        absent_columns = [column for column in columns if column not in data_columns]
        if len(absent_columns) > 0:
            raise GuaranteeNotImplementedError(f"Columns {absent_columns!r} are created without values")
        sources = {column: column for column in columns}
    prop = inherit_relabelled_property(context, data=data, columns=columns, sources=sources)
    return prop


@multi_guarantee(
    guarantee_id="DF-0081",
    api_endpoints=DATAFRAME_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_constructor_index(context: GuaranteeCalculationContext) -> Any:
    """
    A DataFrame takes its index from `index` when it is given: data with an index (a DataFrame or Series) is reindexed
    to it, and data without an index is indexed by it. Otherwise, it keeps the index of data with an index, and gets a
    new default index for data without an index (an array, or literal rows or columns).
    """
    index_property = calculate_constructor_index_property(context, is_series=False)
    return index_property


def _get_columns(context: GuaranteeCalculationContext) -> list[Any]:
    """
    Resolves the columns of a DataFrame built with the constructor: the `columns` argument, the keys of a dict literal,
    or the columns of the data, following the column label convention (see `dille.guarantees`).
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    has_columns = is_given(kwargs, keyword="columns")
    if has_columns:
        columns = _get_label_argument(context, keyword="columns")
        return columns
    has_data = is_given(kwargs, keyword="data")
    if not has_data:
        raise ValueError("A DataFrame without data has no traced columns")
    data_value = kwargs.get_value(keyword="data")
    if isinstance(data_value, nodes.Dict):
        has_constant_keys = all(isinstance(key, nodes.Const) for key, _ in data_value.items)
        if not has_constant_keys:
            raise TypeError("The keys of the data dict are not constants")
        columns = [key.value for key, _ in data_value.items]
        return columns
    data_is_literal = is_literal(data_value)
    if data_is_literal:
        raise GuaranteeNotImplementedError("The columns of literal data are not resolved")
    data = kwargs.get_node(keyword="data", node_type=nodes.NodeNG)
    data_columns = context.state.property_resolver.get_property(node=data, property="columns")
    columns = list(data_columns)
    return columns


def _get_label_argument(context: GuaranteeCalculationContext, *, keyword: str) -> list[Any]:
    """Resolves a list of labels: a sequence of constants, or the `columns` attribute of traced data (`df.columns`)."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    value = kwargs.get_value(keyword=keyword)
    is_columns_attribute = isinstance(value, nodes.Attribute) and value.attrname == "columns"
    if is_columns_attribute:
        attribute_columns = context.state.property_resolver.get_property(node=value.expr, property="columns")
        labels = list(attribute_columns)
        return labels
    labels = get_const_sequence(kwargs, keyword=keyword)
    return labels
