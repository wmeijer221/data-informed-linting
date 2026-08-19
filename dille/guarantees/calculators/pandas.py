from collections.abc import MutableMapping, Sequence
from numbers import Number
from typing import Any, Tuple

import astroid.nodes as nodes
import numpy
from pandas.api.types import is_numeric_dtype

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.util.stats import safe_is_nan


def no_hasna_when_input_is_valid(context: GuaranteeCalculationContext) -> bool:
    """Returns false when the input data is not completely parseable to a number."""
    series = context.kwargs.get("arg")
    if not isinstance(series, nodes.NodeNG):
        raise ValueError("series should be a NodeNG object")
    is_parseable_to_numeric = context.property_resolver.get_properties(node=series, properties="is_parseable_to_numeric")
    has_na = not is_parseable_to_numeric
    return has_na


def fillna_correlation(context: GuaranteeCalculationContext) -> Number:
    raise DilleNotImplementedError("fillna_correlation")


def fillna_variance(context: GuaranteeCalculationContext) -> Number:
    raise DilleNotImplementedError("fillna_variance")


def calculate_hasna_property(context: GuaranteeCalculationContext) -> Any:
    prop = inherit_property(context)
    df_self = context.kwargs.get("self")
    hasna = context.property_resolver.get_properties(node=df_self, properties="hasna", column_name=context.target_column)
    if not hasna:
        return prop

    match (context.property_name):
        case "nunique":
            return _hasna_nunique(df_self, prop, context)
        case "value_counts":
            return _hasna_value_counts(df_self, prop, context)
        case "l2_norm":
            return _hasna_l2_norm(df_self, prop, context)
        case "min":
            return _hasna_min(df_self, prop, context)
        case "max":
            return _hasna_max(df_self, prop, context)
        case _:
            raise DilleNotImplementedError("hasna with " + context.property_name, context)


def _hasna_nunique(df_self: nodes.NodeNG, nunique: int, context: GuaranteeCalculationContext) -> int:
    val = context.kwargs.get_const("value")
    value_counts = context.property_resolver.get_properties(
        node=df_self, properties="value_counts", column_name=context.target_column
    )
    if val not in value_counts:
        nunique += 1
    return nunique


def _hasna_value_counts(
    df_self: nodes.NodeNG, value_counts: MutableMapping, context: GuaranteeCalculationContext
) -> MutableMapping:
    val = context.kwargs.get_const("value")
    shape = context.property_resolver.get_properties(node=df_self, properties="shape", column_name=context.target_column)
    not_na = sum(value_counts)
    na_count = shape[0] - not_na
    if val in value_counts:
        value_counts[val] += na_count
    else:
        value_counts[val] = na_count
    return value_counts


def _hasna_l2_norm(df_self: nodes.NodeNG, l2_norm: float, context: GuaranteeCalculationContext) -> float:
    val = context.kwargs.get_const("value")
    value_counts = context.property_resolver.get_properties(
        node=df_self, properties="value_counts", column_name=context.target_column
    )
    not_na = sum(value_counts)
    new_l2_norm = numpy.sqrt(l2_norm + not_na * val**2)
    return new_l2_norm


def _hasna_min(_: nodes.NodeNG, mn: Number, context: GuaranteeCalculationContext) -> Number:
    val = context.kwargs.get_const("value")
    new_min = min(val, mn)
    return new_min


def _hasna_max(_: nodes.NodeNG, mx: Number, context: GuaranteeCalculationContext) -> Number:
    val = context.kwargs.get_const("value")
    new_min = max(val, mx)
    return new_min


def get_dummies_columns(context: GuaranteeCalculationContext) -> Sequence[str]:
    prefix = context.kwargs.get_const("prefix")
    prefix_sep = context.kwargs.get_const("prefix_sep")
    dummy_na = context.kwargs.get_const("dummy_na")
    input_data = context.kwargs.get("data")
    if not isinstance(input_data, nodes.NodeNG):
        raise ValueError("input_data must be astroid.nodes.NodeNG")
    cols = context.property_resolver.get_properties(node=input_data, properties="columns")
    new_columns = list()
    for i, col in enumerate(cols):
        dtype = context.property_resolver.get_properties(node=input_data, properties="dtype", column_name=col)
        dtype = numpy.dtype(dtype)
        is_numeric = is_numeric_dtype(dtype)
        if is_numeric:
            new_columns.append(col)
            continue
        col_prefix = col if prefix is None else (prefix if isinstance(prefix, str) else prefix[i])
        unique_vals = context.property_resolver.get_properties(node=input_data, properties="unique", column_name=col)
        if not dummy_na:
            unique_vals = (ele for ele in unique_vals if not safe_is_nan(ele))

        new_cols = [f"{col_prefix}{prefix_sep}{ele}" for ele in unique_vals]
        new_columns.extend(new_cols)
    return new_columns


def get_dummies_shape(context: GuaranteeCalculationContext) -> Tuple[int, int]:
    input_data = context.kwargs.get("data")
    if not isinstance(input_data, nodes.NodeNG):
        raise ValueError("input_data but be astroid.nodes.NodeNG")
    rows = context.property_resolver.get_properties(node=input_data, properties="shape")
    rows = rows[0]
    cols = get_dummies_columns(context)
    cols = len(cols)
    shape = (rows, cols)
    return shape


def _get_property_from_old_col(context: GuaranteeCalculationContext, prop_name: str) -> Any:
    input_data = context.kwargs.get("data")
    if not isinstance(input_data, nodes.NodeNG):
        raise ValueError("input_data must be astroid.nodes.NodeNG")
    prefix = context.kwargs.get_const("prefix")
    prefix_sep = context.kwargs.get_const("prefix_sep")
    if context.target_column is None:
        raise ValueError("context.target_column cannot be None")
    old_col = context.target_column.split(prefix_sep)
    old_col = old_col[0]
    if isinstance(prefix, str):
        target_col = old_col
        raise DilleNotImplementedError("_get_property_from_old_col where prefix is a string")
    else:
        old_cols = context.property_resolver.get_properties(node=input_data, properties="columns")
        if prefix is not None:
            col_idx = None
            for i, c in enumerate(prefix):
                if c == old_col:
                    col_idx = i
                    break
            col_idx = int(old_col)
            target_col = old_cols[col_idx]
        else:
            target_col = old_col
    prop = context.property_resolver.get_properties(node=input_data, properties=prop_name, column_name=target_col)
    return prop


def _is_dummied_target_column(context: GuaranteeCalculationContext) -> bool:
    target = context.kwargs.get("data")
    cols = context.property_resolver.get_properties(node=target, properties="columns")
    # TODO: Technically its possible to have a dummy output variable match a column
    # in the original dataset, but I'm ignoring that for now.
    is_dummied = context.target_column not in cols
    return is_dummied


def get_dummies_mean(context: GuaranteeCalculationContext) -> Number:
    is_dummied = _is_dummied_target_column(context)
    if not is_dummied:
        target = context.kwargs.get("data")
        if not isinstance(target, nodes.NodeNG):
            raise ValueError("target must be astroid.nodes.NodeNG")
        prop = context.property_resolver.get_properties(
            node=target, properties=context.property_name, column_name=context.target_column
        )
        return prop

    if context.target_column is None:
        raise ValueError("context.target_column cannot be None")
    prefix_sep = context.kwargs.get_const("prefix_sep")
    if not isinstance(prefix_sep, str):
        raise ValueError("prefix_sep must be a string")
    target_val = context.target_column.split(prefix_sep)
    target_val = prefix_sep.join(target_val[1:])
    unique = _get_property_from_old_col(context, "unique")
    value_count = _get_property_from_old_col(context, "value_counts")
    total = sum(value_count.values)
    mean = 0
    for col, count in zip(unique, value_count.values):
        if col == target_val:
            mean = count
            break
    mean /= total
    return mean


def dataframe_drop_columns(context: GuaranteeCalculationContext):
    ds_name = context.kwargs.get("self")
    if not isinstance(ds_name, nodes.NodeNG):
        raise ValueError("ds_name is not `nodes.NodeNG`")
    orig_cols = context.property_resolver.get_properties(node=ds_name, properties="columns")
    dropped_cols = context.kwargs.get_const("columns")
    if dropped_cols is None:
        return orig_cols
    dropped_cols = set(dropped_cols)
    new_cols = [col for col in orig_cols if col not in dropped_cols]
    return new_cols


def dropna_nunique(context: GuaranteeCalculationContext):
    df_name = context.kwargs.get("self")
    if not isinstance(df_name, nodes.NodeNG):
        raise ValueError("df_name must be astroid.nodes.NodeNG")
    hasna, nunique = context.property_resolver.get_properties(node=df_name, properties=["hasna", "nunique"])
    if hasna:
        nunique -= 1
    return nunique


def dropna_value_counts(context: GuaranteeCalculationContext):
    df_name = context.kwargs.get("self")
    if not isinstance(df_name, nodes.NodeNG):
        raise ValueError("df_name must be astroid.nodes.NodeNG")
    hasna, value_counts = context.property_resolver.get_properties(node=df_name, properties=["hasna", "value_counts"])
    if hasna:
        del value_counts[None]
    return value_counts


def dropna_rows(context: GuaranteeCalculationContext):
    df_name = context.kwargs.get("self")
    if not isinstance(df_name, nodes.NodeNG):
        raise ValueError("df_name must be astroid.nodes.NodeNG")
    hasna, value_counts, shape = context.property_resolver.get_properties(
        node=df_name, properties=["hasna", "value_counts", "shape"]
    )
    if hasna:
        shape = (shape[0], shape[1] - value_counts[None])
    if context.property_name not in {"row_count", "shape"}:
        raise DilleNotImplementedError(f"Cannot perform dropna_rows for property {context.property_name}")
    if context.property_name == "row_count":
        return shape[1]
    return shape
