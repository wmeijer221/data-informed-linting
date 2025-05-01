import numpy as np
import pandas as pd
from typing import Sequence

from dille.guarantees.guarantee_context import GuaranteeContext
from dille.util.astroid_utils import build_kwargs


def mean_is_zscore_mean(context: GuaranteeContext) -> float:
    my_label_key = context.guarantee.variables["dataset"]
    my_kwargs = build_kwargs(context.evaluated_ast_node,
                             context.guarantee.parameters)
    my_labels_name = my_kwargs[my_label_key]
    my_data = context.dataset_tracker.get_properties(my_labels_name)
    my_properties = my_data.properties
    my_mean = my_properties.get_or_calculate(
        key_suffix="mean", calculate=pd.DataFrame.mean, self=my_data.dataset).value

    fit_call = context.call_tracer.get_last_related_call(
        context.evaluated_ast_node, method_name="fit")
    other_key = "other_dataset" if "other_dataset" in context.guarantee.variables else "dataset"
    other_data_key = context.guarantee.variables[other_key]
    other_kwargs = build_kwargs(fit_call, context.guarantee.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_name, fit_call)
    other_properties = other_data.properties
    other_mean = other_properties.get_or_calculate(
        key_suffix="mean", calculate=pd.DataFrame.mean, self=other_data.dataset).value
    other_std = other_properties.get_or_calculate(
        key_suffix="std", calculate=pd.DataFrame.std, self=other_data.dataset).value

    # TODO: This curently doesn't generalize to non-arrays
    assert len(my_mean) == len(other_mean) and len(other_mean) == len(other_std), \
        'Sequence lengths must be the same.'
    new_mean = [(m - o) / s for m, o, s in zip(my_mean, other_mean, other_std)]

    return new_mean


def mean_is_offset_mean(context: GuaranteeContext) -> Sequence[float] | float:
    my_label_key = context.guarantee.variables["dataset"]
    my_kwargs = build_kwargs(context.evaluated_ast_node,
                             context.guarantee.parameters)
    my_labels_name = my_kwargs[my_label_key]
    my_data = context.dataset_tracker.get_properties(my_labels_name)
    my_properties = my_data.properties
    my_mean = my_properties.get_or_calculate(
        key_suffix="mean", calculate=pd.DataFrame.mean, self=my_data.dataset).value

    fit_call = context.call_tracer.get_last_related_call(
        context.evaluated_ast_node, method_name="fit")
    other_key = "other_dataset" if "other_dataset" in context.guarantee.variables else "dataset"
    other_data_key = context.guarantee.variables[other_key]
    other_kwargs = build_kwargs(fit_call, context.guarantee.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_name, fit_call)
    other_properties = other_data.properties
    other_mean = other_properties.get_or_calculate(
        key_suffix="mean", calculate=pd.DataFrame.mean, self=other_data.dataset).value

    assert len(my_mean) == len(other_mean), \
        'Sequence lengths must be the same.'
    new_mean = [m - o for m, o in zip(my_mean, other_mean)]

    return new_mean


def std_is_std_ratio(context: GuaranteeContext) -> float:
    my_label_key = context.guarantee.variables["dataset"]
    my_kwargs = build_kwargs(context.evaluated_ast_node,
                             context.guarantee.parameters)
    my_labels_name = my_kwargs[my_label_key]
    my_data = context.dataset_tracker.get_properties(my_labels_name)
    my_properties = my_data.properties
    my_std = my_properties.get_or_calculate(
        key_suffix="std", calculate=pd.DataFrame.std,  self=my_data.dataset).value

    fit_call = context.call_tracer.get_last_related_call(
        context.evaluated_ast_node, method_name="fit")
    other_key = "other_dataset" if "other_dataset" in context.guarantee.variables else "dataset"
    other_data_key = context.guarantee.variables[other_key]
    other_kwargs = build_kwargs(fit_call, context.guarantee.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_name, fit_call)
    other_properties = other_data.properties
    other_std = other_properties.get_or_calculate(
        key_suffix="std", calculate=pd.DataFrame.std, self=other_data.dataset).value

    assert len(my_std) == len(other_std), \
        'Sequence lengths must be the same.'
    new_std = [m / o for m, o in zip(my_std, other_std)]

    return new_std


def properties_are_identical(context: GuaranteeContext) -> float:
    return 0
