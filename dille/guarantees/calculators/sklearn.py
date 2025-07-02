import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.util import get_target_from_previous_or_self


def mean_is_zscore_mean(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    transform_mean = context.property_helper.get_property_unsafe(
        transform_data, "mean", context.target_column)
    fit_mean = context.property_helper.get_property_unsafe(
        fit_data, "mean", context.target_column)
    fit_std = context.property_helper.get_property_unsafe(
        fit_data, "std", context.target_column)

    new_mean = (transform_mean - fit_mean) / fit_std
    return new_mean


def mean_is_offset_mean(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    transform_mean = context.property_helper.get_property_unsafe(
        transform_data, "mean", context.target_column)
    fit_mean = context.property_helper.get_property_unsafe(
        fit_data, "mean", context.target_column)

    new_mean = transform_mean - fit_mean
    return new_mean


def std_is_std_ratio(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    transform_std = context.property_helper.get_property_unsafe(
        transform_data, "std", context.target_column)
    fit_std = context.property_helper.get_property_unsafe(
        fit_data, "std", context.target_column)

    new_std = transform_std / fit_std
    return new_std


def transformed_l2_norm_from_fit_l2_norm(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    transform_std = context.property_helper.get_property_unsafe(
        transform_data, "std", context.target_column)
    transform_mean = context.property_helper.get_property_unsafe(
        transform_data, "mean", context.target_column)
    fit_l2 = context.property_helper.get_property_unsafe(
        fit_data, "l2_norm", context.target_column)
    fit_sum = context.property_helper.get_property_unsafe(
        fit_data, "sum", context.target_column)
    fit_shape = context.property_helper.get_property_unsafe(
        fit_data, "shape", context.target_column)
    n = fit_shape[0]
    fit_ss = fit_l2**2
    new_l2 = fit_ss
    new_l2 -= 2 * transform_mean * fit_sum
    new_l2 += n * transform_mean**2
    new_l2 = numpy.sqrt(new_l2) / transform_std
    return new_l2


def mean_centered_l2_norm(context: GuaranteeCalculationContext):
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    fit_l2 = context.property_helper.get_property_unsafe(
        fit_data, "l2_norm", context.target_column)
    transform_mean = context.property_helper.get_property_unsafe(
        transform_data, "mean", context.target_column)
    fit_sum = context.property_helper.get_property_unsafe(
        fit_data, "sum", context.target_column)
    fit_shape = context.property_helper.get_property_unsafe(
        fit_data, "shape", context.target_column)
    fit_ss = fit_l2**2
    n = fit_shape[0]
    new_l2 = fit_ss
    new_l2 -= 2 * transform_mean * fit_sum
    new_l2 += n * transform_mean**2
    new_l2 = numpy.sqrt(new_l2)
    return new_l2


def std_scaled_l2_norm(context: GuaranteeCalculationContext):
    fit_data = get_target_from_previous_or_self(context)
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    fit_l2 = context.property_helper.get_property_unsafe(
        fit_data, "l2_norm", context.target_column)
    transform_std = context.property_helper.get_property_unsafe(
        transform_data, "std", context.target_column)
    new_l2 = fit_l2 / transform_std
    return new_l2
