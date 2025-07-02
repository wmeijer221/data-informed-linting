from numbers import Number
from collections.abc import Mapping
from typing import Any

import astroid
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


def no_hasna_when_input_is_valid(context: GuaranteeCalculationContext) -> bool:
    """Returns false when the input data is not completely parseable to a number."""
    series = context.kwargs.get("arg")
    is_parseable_to_numeric = context.property_helper.get_property_unsafe(
        series, "is_parseable_to_numeric")
    has_na = not is_parseable_to_numeric
    return has_na


def fillna_correlation(context: GuaranteeCalculationContext) -> Number:
    raise DilleNotImplementedError("fillna_correlation")


def fillna_variance(context: GuaranteeCalculationContext) -> Number:
    raise DilleNotImplementedError("fillna_variance")


def calculate_hasna_property(context: GuaranteeCalculationContext) -> Any:
    prop = inherit_property(context)
    df_self = context.kwargs.get("self")
    hasna = context.property_helper.get_property_unsafe(
        df_self, "hasna", context.target_column)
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
            raise DilleNotImplementedError(
                "hasna with " + context.property_name)


def _hasna_nunique(df_self: astroid.NodeNG, nunique: int, context: GuaranteeCalculationContext) -> int:
    val = context.kwargs.get_const("value")
    value_counts = context.property_helper.get_property_unsafe(
        df_self, "value_counts", context.target_column)
    if val not in value_counts:
        nunique += 1
    return nunique


def _hasna_value_counts(df_self: astroid.NodeNG, value_counts: Mapping, context: GuaranteeCalculationContext) -> int:
    val = context.kwargs.get_const("value")
    shape = context.property_helper.get_property_unsafe(
        df_self, "shape", context.target_column)
    not_na = sum(value_counts)
    na_count = shape[0] - not_na
    if val in value_counts:
        value_counts[val] += na_count
    else:
        value_counts[val] = na_count
    return value_counts


def _hasna_l2_norm(df_self: astroid.NodeNG, l2_norm: float, context: GuaranteeCalculationContext) -> float:
    val = context.kwargs.get_const("value")
    value_counts = context.property_helper.get_property_unsafe(
        df_self, "value_counts", context.target_column)
    not_na = sum(value_counts)
    new_l2_norm = numpy.sqrt(l2_norm + not_na * val**2)
    return new_l2_norm


def _hasna_min(_: astroid.NodeNG, mn: Number, context: GuaranteeCalculationContext) -> Number:
    val = context.kwargs.get_const("value")
    new_min = min(val, mn)
    return new_min


def _hasna_max(_: astroid.NodeNG, mx: Number, context: GuaranteeCalculationContext) -> Number:
    val = context.kwargs.get_const("value")
    new_min = max(val, mx)
    return new_min
