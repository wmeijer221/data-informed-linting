"""
Guarantees of `pandas.get_dummies` on DataFrames and Series.

Columns that are not encoded are passed through unchanged; the properties of an indicator column follow from how
often its level occurs in its source column. Unsupported configurations raise `GuaranteeNotImplementedError`.
"""

from typing import Any

import astroid.nodes as nodes
import numpy

from dille.astroid_tools.kwargs.util import get_const_or_sequence
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import inherit_index_property
from dille.guarantees.calculators.indicators import (
    INDICATOR_PROPERTIES,
    IndicatorColumn,
    calculate_indicator_correlations,
    calculate_indicator_property,
    count_indicator,
    get_indicator_column,
)
from dille.guarantees.calculators.subscript import is_series_subscript
from dille.guarantees.decorators import guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_ENDPOINT = "pandas.get_dummies"
_ENCODED_DTYPES = ("object", "string", "str")
_UNSUPPORTED_DTYPES = ("category",)
_DEFAULT_DTYPE = "bool"
# The properties of a single column that are calculated for indicators; other columns pass them through.
_COLUMN_PROPERTIES = INDICATOR_PROPERTIES


@guarantee(
    guarantee_id="PD-0003",
    api_endpoint=_ENDPOINT,
    applies_to=_COLUMN_PROPERTIES,
)
def get_dummies_column_property(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates a property of a column of the result. Columns that are not encoded are passed through unchanged; an
    indicator column is calculated from how often its value occurs in its source column.
    """
    data = _get_data(context)
    layout = _get_layout(context, data=data)
    output_column = _get_output_column(context, layout=layout)
    if output_column.kind == "passthrough":
        prop = context.state.property_resolver.get_property(
            node=data, property=context.property_name, column_name=output_column.source
        )
        return prop
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    indicator_count = count_indicator(context, data=data, indicator=output_column, row_count=row_count)
    dtype = _get_dtype(context)
    prop = calculate_indicator_property(context, indicator_count=indicator_count, row_count=row_count, dtype=dtype)
    return prop


@guarantee(
    guarantee_id="PD-0010",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def get_dummies_structure(context: GuaranteeCalculationContext) -> Any:
    """The result consists of the columns that are not encoded, followed by the indicators; every row is kept."""
    data = _get_data(context)
    layout = _get_layout(context, data=data)
    columns = [output_column.name for output_column in layout]
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    if context.target_column is None:
        shape = (row_count, len(columns))
        return shape
    # Raises a `KeyError` if the target column is not part of the result.
    _get_output_column(context, layout=layout)
    shape = (row_count,)
    return shape


@guarantee(
    guarantee_id="PD-0013",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman", "pearson", "kendall"),
)
def get_dummies_correlation(context: GuaranteeCalculationContext) -> dict[Any, float]:
    """
    Calculates the correlations of a column against every result column. The indicators of one source column are
    mutually exclusive, so their correlations follow from the value counts; for binary columns, the three coefficients
    coincide. Correlations against columns of other sources are not derivable, so these are only supported when the
    result encodes a single column and passes none through.
    """
    data = _get_data(context)
    layout = _get_layout(context, data=data)
    output_column = _get_output_column(context, layout=layout)
    passes_everything_through = all(column.kind == "passthrough" for column in layout)
    if passes_everything_through:
        # Nothing is encoded, so the result equals the input.
        prop = context.state.property_resolver.get_property(
            node=data, property=context.property_name, column_name=output_column.source
        )
        return prop
    sources = {column.source for column in layout}
    passes_any_through = any(column.kind == "passthrough" for column in layout)
    if len(sources) != 1 or passes_any_through:
        raise GuaranteeNotDerivableError(
            context,
            reason="Correlations between indicators and columns of other sources depend on their joint distribution",
        )
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    indicator_counts = dict()
    for column in layout:
        indicator_counts[column.name] = count_indicator(context, data=data, indicator=column, row_count=row_count)
    correlation = calculate_indicator_correlations(indicator_counts, target=output_column.name, row_count=row_count)
    return correlation


@guarantee(
    guarantee_id="PD-0023",
    api_endpoint=_ENDPOINT,
    applies_to=("is_nd_array",),
)
def get_dummies_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    # `pandas.get_dummies` always returns a DataFrame.
    return False


@guarantee(
    guarantee_id="PD-0034",
    api_endpoint=_ENDPOINT,
    applies_to=INDEX_PROPERTIES,
)
def get_dummies_index(context: GuaranteeCalculationContext) -> Any:
    """Encoding replaces columns by indicator columns, and keeps every row with its index entry."""
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="data", node_type=nodes.NodeNG)
    index_property = inherit_index_property(context, data=data)
    return index_property


def _get_data(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="data")
    shape = context.state.property_resolver.get_property(node=data, property="shape")
    if len(shape) != 2:
        # Dille models a Series as a single-column frame, so only other one-dimensional data ends up here.
        raise GuaranteeNotImplementedError("get_dummies guarantees support only DataFrames and Series")
    return data


def _get_layout(context: GuaranteeCalculationContext, *, data: nodes.NodeNG) -> list[IndicatorColumn]:
    """
    Mirrors how `pandas.get_dummies` builds its result: the columns that are not encoded, in their input order,
    followed by the indicators of every encoded column.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    is_sparse = kwargs.get_const(keyword="sparse")
    if is_sparse:
        raise GuaranteeNotImplementedError("get_dummies guarantees do not support sparse results")
    prefix_sep = kwargs.get_const(keyword="prefix_sep")
    if not isinstance(prefix_sep, str):
        raise GuaranteeNotImplementedError(
            f"get_dummies guarantees require a single string prefix_sep, received {prefix_sep!r}"
        )
    data_columns = context.state.property_resolver.get_property(node=data, property="columns")
    input_columns = list(data_columns)
    is_series = is_series_subscript(context, node=data)
    if is_series:
        # A Series has a single column.
        column = input_columns[0]
        layout = _get_series_layout(context, data=data, column=column, prefix_sep=prefix_sep)
        return layout
    encoded_columns = _get_encoded_columns(context, data=data, input_columns=input_columns)
    prefixes = _get_prefixes(context, encoded_columns=encoded_columns)
    layout = [
        IndicatorColumn(name=column, source=column, kind="passthrough")
        for column in input_columns
        if column not in encoded_columns
    ]
    for column, prefix in zip(encoded_columns, prefixes):
        indicators = _get_indicators(context, data=data, column=column, prefix=prefix, prefix_sep=prefix_sep)
        layout.extend(indicators)
    names = [output_column.name for output_column in layout]
    if len(set(names)) != len(names):
        raise GuaranteeNotImplementedError("get_dummies guarantees do not support duplicate column labels")
    return layout


def _get_series_layout(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: Any, prefix_sep: str
) -> list[IndicatorColumn]:
    """
    Unlike the columns of a DataFrame, a Series is always encoded, whatever its dtype, and its indicators are labelled
    by their values alone unless a prefix is given. The `columns` argument is ignored.
    """
    dtype = _get_column_dtype(context, node=data, column=column)
    if dtype in _UNSUPPORTED_DTYPES:
        raise GuaranteeNotImplementedError("get_dummies of a categorical column includes unused categories, which are unknown")
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    prefix = get_const_or_sequence(kwargs, keyword="prefix")
    if prefix is not None and not isinstance(prefix, str):
        raise GuaranteeNotImplementedError(f"get_dummies of a Series requires a string prefix, received {prefix!r}")
    layout = _get_indicators(context, data=data, column=column, prefix=prefix, prefix_sep=prefix_sep)
    return layout


def _get_encoded_columns(context: GuaranteeCalculationContext, *, data: nodes.NodeNG, input_columns: list[Any]) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    requested_columns = get_const_or_sequence(kwargs, keyword="columns")
    if requested_columns is None:
        encoded_dtypes = list(_ENCODED_DTYPES)
        encoded_dtypes.extend(_UNSUPPORTED_DTYPES)
        encoded_columns = list()
        for column in input_columns:
            dtype = _get_column_dtype(context, node=data, column=column)
            if dtype in encoded_dtypes:
                encoded_columns.append(column)
    elif isinstance(requested_columns, list):
        unknown_columns = [column for column in requested_columns if column not in input_columns]
        if len(unknown_columns) > 0:
            raise KeyError(f"get_dummies columns {unknown_columns!r} are not part of the input")
        encoded_columns = requested_columns
    else:
        raise TypeError(f"get_dummies requires a list-like `columns`, received {requested_columns!r}")
    for column in encoded_columns:
        dtype = _get_column_dtype(context, node=data, column=column)
        if dtype in _UNSUPPORTED_DTYPES:
            raise GuaranteeNotImplementedError(
                "get_dummies of a categorical column includes unused categories, which are unknown"
            )
    return encoded_columns


def _get_prefixes(context: GuaranteeCalculationContext, *, encoded_columns: list[Any]) -> list[Any]:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    prefix = get_const_or_sequence(kwargs, keyword="prefix")
    if prefix is None:
        prefixes = list(encoded_columns)
    elif isinstance(prefix, str):
        prefixes = [prefix for _ in encoded_columns]
    elif isinstance(prefix, list):
        if len(prefix) != len(encoded_columns):
            raise ValueError(f"get_dummies received {len(prefix)} prefixes for {len(encoded_columns)} encoded columns")
        prefixes = prefix
    else:
        raise GuaranteeNotImplementedError(f"get_dummies guarantees do not support prefix {prefix!r}")
    return prefixes


def _get_indicators(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: Any, prefix: Any, prefix_sep: str
) -> list[IndicatorColumn]:
    """
    pandas creates an indicator for every distinct non-missing value in sorted order, optionally appends a
    missing-value indicator, and optionally drops the first indicator. Without a prefix (only for a Series), an
    indicator is labelled by its value alone.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    value_counts = get_value_counts_dict(context, node=data, column=column)
    values = sorted(value_counts)
    indicators = list()
    for value in values:
        name = value if prefix is None else f"{prefix}{prefix_sep}{value}"
        indicator = IndicatorColumn(name=name, source=column, kind="indicator", values=(value,))
        indicators.append(indicator)
    create_dummy_for_na_values = kwargs.get_const(keyword="dummy_na")
    if create_dummy_for_na_values:
        if prefix is None:
            # TODO: Support this (e.g., with a column "NaN"), or add a rule that requires a prefix with `dummy_na=True` (#101).
            raise GuaranteeNotImplementedError("Without a prefix, the missing-value indicator is labelled NaN")
        missing_indicator = IndicatorColumn(
            name=f"{prefix}{prefix_sep}nan", source=column, kind="indicator", includes_missing=True
        )
        indicators.append(missing_indicator)
    drop_first = kwargs.get_const(keyword="drop_first")
    if drop_first:
        indicators = indicators[1:]
    return indicators


def _get_column_dtype(context: GuaranteeCalculationContext, *, node: nodes.NodeNG, column: Any) -> str:
    dtype = context.state.property_resolver.get_property(node=node, property="dtype", column_name=column)
    dtype_name = str(dtype)
    return dtype_name


def _get_output_column(context: GuaranteeCalculationContext, *, layout: list[IndicatorColumn]) -> IndicatorColumn:
    output_column = get_indicator_column(layout, name=context.target_column)
    return output_column


def _get_dtype(context: GuaranteeCalculationContext) -> str:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    dtype = kwargs.get_const(keyword="dtype")
    if dtype is None:
        return _DEFAULT_DTYPE
    if not isinstance(dtype, str):
        raise GuaranteeNotImplementedError(f"get_dummies guarantees require a string dtype, received {dtype!r}")
    numpy_dtype = numpy.dtype(dtype)
    dtype_name = numpy_dtype.name
    return dtype_name
