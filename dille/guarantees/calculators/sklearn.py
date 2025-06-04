from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.util.astroid.call_interface import extract_call_arguments_from_node


def mean_is_zscore_mean(context: GuaranteeCalculationContext) -> float:
    transform_data = context.kwargs.get("X")
    fit = "sklearn.preprocessing.StandardScaler.fit"
    fit_call = context.call_tracer.get_last_call_of_type(fit)
    fit_kwargs = extract_call_arguments_from_node(fit_call)
    fit_data = fit_kwargs.get("X")

    transform_mean = context.property_helper.get_property_unsafe(transform_data, "mean", context.target_column)
    fit_mean = context.property_helper.get_property_unsafe(fit_data, "mean", context.target_column)
    fit_std = context.property_helper.get_property_unsafe(fit_data, "std", context.target_column)

    new_mean = (transform_mean - fit_mean) / fit_std
    return new_mean


def mean_is_offset_mean(context: GuaranteeCalculationContext) -> float:
    transform_data = context.kwargs.get("X")
    fit = "sklearn.preprocessing.StandardScaler.fit"
    fit_call = context.call_tracer.get_last_call_of_type(fit)
    fit_kwargs = extract_call_arguments_from_node(fit_call)
    fit_data = fit_kwargs.get("X")

    transform_mean = context.property_helper.get_property_unsafe(transform_data, "mean", context.target_column)
    fit_mean = context.property_helper.get_property_unsafe(fit_data, "mean", context.target_column)

    new_mean = transform_mean - fit_mean
    return new_mean


def std_is_std_ratio(context: GuaranteeCalculationContext) -> float:
    transform_data = context.kwargs.get("X")
    fit = "sklearn.preprocessing.StandardScaler.fit"
    fit_call = context.call_tracer.get_last_call_of_type(fit)
    fit_kwargs = extract_call_arguments_from_node(fit_call)
    fit_data = fit_kwargs.get("X")

    transform_std = context.property_helper.get_property_unsafe(transform_data, "std", context.target_column)
    fit_std = context.property_helper.get_property_unsafe(fit_data, "std", context.target_column)

    new_std = transform_std / fit_std
    return new_std


def properties_are_identical(context: GuaranteeCalculationContext):
    # TODO: This.
    raise NotImplementedError()
