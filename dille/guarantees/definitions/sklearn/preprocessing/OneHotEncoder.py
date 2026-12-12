"""
Guarantees of `sklearn.preprocessing.OneHotEncoder`, which encodes every input column as one indicator column per
category, labelled `<column>_<category>` like `get_feature_names_out()`. The categories are the sorted values of the
data the encoder was fitted on, with a missing value as a category of its own (labelled `<column>_nan`). Rare categories
can be merged into a `<column>_infrequent_sklearn` indicator (`min_frequency`, `max_categories`), and one category per
column can be dropped (`drop`). `transform` takes the categories from the fit call and the counts from its own input.
"""

from typing import Any

import astroid.nodes as nodes
import numpy

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import is_given
from dille.astroid_tools.static_values import resolve_static_dtype, resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.indicators import (
    IndicatorColumn,
    calculate_indicator_correlations,
    calculate_indicator_property,
    count_indicator,
    get_indicator_column,
)
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs, get_fitted_input
from dille.guarantees.calculators.value_mapping import is_missing_value
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict, select_target_columns

_ENDPOINT = "sklearn.preprocessing.OneHotEncoder"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.fit_transform", f"{_ENDPOINT}.transform")
_INFREQUENT_CATEGORY = "infrequent_sklearn"
_DEFAULT_DTYPE = "float64"
# Unknown categories are encoded as the infrequent category with these options, if there is one.
_INFREQUENT_UNKNOWN_OPTIONS = ("infrequent_if_exist", "warn")


@multi_guarantee(
    guarantee_id="OHE-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def one_hot_encoder_structure(context: GuaranteeCalculationContext) -> Any:
    """Every input column is replaced by its indicators, in the order of the input columns; every row is kept."""
    layout = _get_layout(context)
    columns = [indicator.name for indicator in layout]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(columns)
        return column_count
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    if context.target_column is None:
        shape = (row_count, len(columns))
        return shape
    # Raises a `KeyError` if the target column is not part of the result.
    get_indicator_column(layout, name=context.target_column)
    # Mirrors the `shape` shadow property, which reports the shape of the requested column.
    shape = (row_count,)
    return shape


@multi_guarantee(
    guarantee_id="OHE-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("nunique", "hasna", "value_counts"),
)
def one_hot_encoder_indicator_statistics(context: GuaranteeCalculationContext) -> Any:
    """An indicator is set for the rows whose value is one of its categories; it has no missing values."""
    layout = _get_layout(context)
    indicator = get_indicator_column(layout, name=context.target_column)
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    indicator_count = count_indicator(context, data=data, indicator=indicator, row_count=row_count)
    dtype = _get_output_dtype(context)
    prop = calculate_indicator_property(context, indicator_count=indicator_count, row_count=row_count, dtype=dtype)
    return prop


@multi_guarantee(
    guarantee_id="OHE-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("spearman",),
)
def one_hot_encoder_correlation(context: GuaranteeCalculationContext) -> dict[Any, float]:
    """
    The indicators of one input column are mutually exclusive (rows of unknown categories set none), so their
    correlations follow from the counts. Correlations between indicators of different input columns depend on the joint
    distribution of those columns, so they are only derivable when a single column is encoded.
    """
    data = _get_input(context)
    input_columns = context.state.property_resolver.get_property(node=data, property="columns")
    if len(input_columns) != 1:
        raise GuaranteeNotDerivableError(
            context,
            reason="Correlations between indicators of different input columns depend on their joint distribution",
        )
    layout = _get_layout(context)
    target = get_indicator_column(layout, name=context.target_column)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    indicator_counts = {
        indicator.name: count_indicator(context, data=data, indicator=indicator, row_count=row_count) for indicator in layout
    }
    correlation = calculate_indicator_correlations(indicator_counts, target=target.name, row_count=row_count)
    return correlation


@multi_guarantee(
    guarantee_id="OHE-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def one_hot_encoder_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _get_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    return data


def _get_layout(context: GuaranteeCalculationContext) -> list[IndicatorColumn]:
    """Mirrors how OneHotEncoder builds its output: the indicators of every input column, in the input's order."""
    constructor_kwargs = get_constructor_kwargs(context)
    _require_supported_configuration(constructor_kwargs)
    fit_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT, data_parameter="X")
    fit_columns = context.state.property_resolver.get_property(node=fit_data, property="columns")
    columns = list(fit_columns)
    drops = _get_drop_per_column(context, constructor_kwargs=constructor_kwargs, column_count=len(columns))
    data = _get_input(context)
    layout = list()
    for column, drop in zip(columns, drops):
        indicators = _get_column_indicators(
            context, fit_data=fit_data, data=data, column=column, drop=drop, constructor_kwargs=constructor_kwargs
        )
        layout.extend(indicators)
    return layout


def _require_supported_configuration(constructor_kwargs: EnrichedKwargs) -> None:
    for keyword, supported_value in (("categories", "auto"), ("feature_name_combiner", "concat")):
        if constructor_kwargs.is_default_kwarg(keyword=keyword):
            continue
        value = constructor_kwargs.get_value(keyword=keyword)
        is_supported = isinstance(value, nodes.Const) and value.value == supported_value
        if not is_supported:
            raise GuaranteeNotImplementedError(f"OneHotEncoder guarantees only support {keyword}={supported_value!r}")


def _get_column_indicators(
    context: GuaranteeCalculationContext,
    *,
    fit_data: nodes.NodeNG,
    data: nodes.NodeNG,
    column: Any,
    drop: tuple[str, Any],
    constructor_kwargs: EnrichedKwargs,
) -> list[IndicatorColumn]:
    """
    Builds the indicators of one input column: one per frequent category (in sorted order, a missing value last),
    followed by one for the infrequent categories, without the dropped category.
    """
    categories, counts = _get_categories(context, data=fit_data, column=column)
    row_count = context.state.property_resolver.get_property(node=fit_data, property="row_count")
    infrequent = _identify_infrequent(constructor_kwargs, counts=counts, row_count=row_count)
    dropped_index = _get_dropped_index(drop, categories=categories)
    if len(infrequent) > 0 and drop[0] != "none":
        raise GuaranteeNotImplementedError("OneHotEncoder guarantees do not support `drop` with infrequent categories")
    unknown_values, has_unknown_missing = _get_unknown_values(context, data=data, column=column, categories=categories)
    has_unknown = len(unknown_values) > 0 or has_unknown_missing
    handle_unknown = constructor_kwargs.get_const(keyword="handle_unknown")
    if has_unknown and handle_unknown == "error":
        raise ValueError(f"Found unknown categories in column {column!r} during transform")
    indicators = list()
    for index, category in enumerate(categories):
        if index in infrequent:
            continue
        if index == dropped_index:
            continue
        is_missing = is_missing_value(category)
        values = tuple() if is_missing else (category,)
        indicator = IndicatorColumn(
            name=f"{column}_{category}", source=column, kind="indicator", values=values, includes_missing=is_missing
        )
        indicators.append(indicator)
    if len(infrequent) == 0:
        return indicators
    infrequent_categories = [categories[index] for index in sorted(infrequent)]
    values = [category for category in infrequent_categories if not is_missing_value(category)]
    includes_missing = len(values) < len(infrequent_categories)
    if handle_unknown in _INFREQUENT_UNKNOWN_OPTIONS:
        # Unknown categories are encoded as infrequent.
        values.extend(unknown_values)
        includes_missing = includes_missing or has_unknown_missing
    infrequent_indicator = IndicatorColumn(
        name=f"{column}_{_INFREQUENT_CATEGORY}",
        source=column,
        kind="indicator",
        values=tuple(values),
        includes_missing=includes_missing,
    )
    indicators.append(infrequent_indicator)
    return indicators


def _get_categories(context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: Any) -> tuple[list[Any], list[int]]:
    """The categories are the sorted distinct values, with a missing value last, as `numpy.unique` orders them."""
    value_counts = get_value_counts_dict(context, node=data, column=column)
    try:
        categories = sorted(value_counts)
    except TypeError as ex:
        raise GuaranteeNotImplementedError(f"The categories of column {column!r} cannot be ordered") from ex
    counts = [value_counts[category] for category in categories]
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    missing_count = row_count - sum(counts)
    if missing_count > 0:
        categories.append(numpy.nan)
        counts.append(missing_count)
    return categories, counts


def _identify_infrequent(constructor_kwargs: EnrichedKwargs, *, counts: list[int], row_count: int) -> set[int]:
    """
    Mirrors `_BaseEncoder._identify_infrequent` (scikit-learn 1.7). OneHotEncoder counts a missing value like any other
    category. Categories below `min_frequency` are infrequent; if more than `max_categories` (including the infrequent
    one) remain, the least frequent are infrequent too, where a stable sort breaks ties by category order.
    """
    min_frequency = constructor_kwargs.get_const(keyword="min_frequency")
    max_categories = constructor_kwargs.get_const(keyword="max_categories")
    infrequent = set()
    if isinstance(min_frequency, int) and not isinstance(min_frequency, bool):
        infrequent = {index for index, count in enumerate(counts) if count < min_frequency}
    elif isinstance(min_frequency, float):
        threshold = row_count * min_frequency
        infrequent = {index for index, count in enumerate(counts) if count < threshold}
    elif min_frequency is not None:
        raise GuaranteeNotImplementedError(f"OneHotEncoder guarantees do not support min_frequency={min_frequency!r}")
    current_feature_count = len(counts) - len(infrequent) + 1
    if max_categories is None or max_categories >= current_feature_count:
        return infrequent
    frequent_category_count = max_categories - 1
    if frequent_category_count == 0:
        all_infrequent = set(range(len(counts)))
        return all_infrequent
    ascending = sorted(range(len(counts)), key=lambda index: counts[index])
    infrequent.update(ascending[:-frequent_category_count])
    return infrequent


def _get_drop_per_column(
    context: GuaranteeCalculationContext, *, constructor_kwargs: EnrichedKwargs, column_count: int
) -> list[tuple[str, Any]]:
    """
    Resolves how each input column drops a category: `("none", None)`, `("first", None)`, `("if_binary", None)`, or
    `("value", category)` for an explicit category.
    """
    if not is_given(constructor_kwargs, keyword="drop"):
        no_drops = [("none", None) for _ in range(column_count)]
        return no_drops
    drop = resolve_static_value(context.state.data_tracer, node=constructor_kwargs.get_node(keyword="drop"))
    if isinstance(drop, list | tuple):
        if len(drop) != column_count:
            raise ValueError(f"`drop` should have length equal to the number of features ({column_count})")
        drops = [("value", category) for category in drop]
        return drops
    if drop not in ("first", "if_binary"):
        raise ValueError(f"Invalid OneHotEncoder drop {drop!r}")
    rule_drops = [(drop, None) for _ in range(column_count)]
    return rule_drops


def _get_dropped_index(drop: tuple[str, Any], *, categories: list[Any]) -> int | None:
    """Returns the index of the category that is dropped, or `None` if every category is kept."""
    rule, category = drop
    match rule:
        case "none":
            return None
        case "first":
            # The first category is dropped.
            return 0
        case "if_binary":
            dropped_index = 0 if len(categories) == 2 else None
            return dropped_index
        case _:
            matches = [index for index, candidate in enumerate(categories) if _is_same_category(candidate, category)]
            if len(matches) == 0:
                raise ValueError(f"The category {category!r} to drop is not a category of the column")
            dropped_index = matches[0]
            return dropped_index


def _is_same_category(category: Any, other: Any) -> bool:
    if is_missing_value(category) or is_missing_value(other):
        is_same = is_missing_value(category) and is_missing_value(other)
        return is_same
    is_same = category == other
    return is_same


def _get_unknown_values(
    context: GuaranteeCalculationContext, *, data: nodes.NodeNG, column: Any, categories: list[Any]
) -> tuple[list[Any], bool]:
    """Returns the values of the transformed column that are no category, and whether a missing value is unknown."""
    value_counts = get_value_counts_dict(context, node=data, column=column)
    known_values = [category for category in categories if not is_missing_value(category)]
    unknown_values = [value for value in value_counts if value not in known_values]
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    has_missing = row_count > sum(value_counts.values())
    has_missing_category = len(known_values) < len(categories)
    has_unknown_missing = has_missing and not has_missing_category
    return unknown_values, has_unknown_missing


def _get_output_dtype(context: GuaranteeCalculationContext) -> str:
    constructor_kwargs = get_constructor_kwargs(context)
    if constructor_kwargs.is_default_kwarg(keyword="dtype"):
        return _DEFAULT_DTYPE
    dtype = resolve_static_dtype(context.state.data_tracer, node=constructor_kwargs.get_node(keyword="dtype"))
    dtype_name = numpy.dtype(dtype).name
    return dtype_name
