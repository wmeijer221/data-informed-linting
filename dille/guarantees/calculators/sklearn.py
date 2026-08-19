import astroid.nodes as nodes
import numpy

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.util import get_target_from_previous_or_self


def mean_is_zscore_mean(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    transform_mean = context.property_resolver.get_properties(
        node=transform_data, properties="mean", column_name=context.target_column
    )
    fit_mean, fit_std = context.property_resolver.get_properties(
        node=fit_data, properties=["mean", "std"], column_name=context.target_column
    )
    new_mean = (transform_mean - fit_mean) / fit_std
    return new_mean


def mean_is_offset_mean(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    transform_mean = context.property_resolver.get_properties(
        node=transform_data, properties="mean", column_name=context.target_column
    )
    fit_mean = context.property_resolver.get_properties(node=fit_data, properties="mean", column_name=context.target_column)
    new_mean = transform_mean - fit_mean
    return new_mean


def std_is_std_ratio(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    transform_std = context.property_resolver.get_properties(
        node=transform_data, properties="std", column_name=context.target_column
    )
    fit_std = context.property_resolver.get_properties(node=fit_data, properties="std", column_name=context.target_column)
    new_std = transform_std / fit_std
    return new_std


def transformed_l2_norm_from_fit_l2_norm(context: GuaranteeCalculationContext) -> float:
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    transform_std, transform_mean = context.property_resolver.get_properties(
        node=transform_data, properties=["std", "mean"], column_name=context.target_column
    )
    fit_l2, fit_sum, fit_shape = context.property_resolver.get_properties(
        node=fit_data, properties=["l2_norm", "sum", "shape"], column_name=context.target_column
    )
    n = fit_shape[0]
    fit_ss = fit_l2**2
    new_l2 = fit_ss
    new_l2 -= 2 * transform_mean * fit_sum
    new_l2 += n * transform_mean**2
    new_l2 = numpy.sqrt(new_l2) / transform_std
    return new_l2


def mean_centered_l2_norm(context: GuaranteeCalculationContext):
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    fit_l2, fit_sum, fit_shape = context.property_resolver.get_properties(
        node=fit_data, properties=["l2_norm", "sum", "shape"], column_name=context.target_column
    )
    transform_mean = context.property_resolver.get_properties(
        node=transform_data, properties="mean", column_name=context.target_column
    )
    fit_ss = fit_l2**2
    n = fit_shape[0]
    new_l2 = fit_ss
    new_l2 -= 2 * transform_mean * fit_sum
    new_l2 += n * transform_mean**2
    new_l2 = numpy.sqrt(new_l2)
    return new_l2


def std_scaled_l2_norm(context: GuaranteeCalculationContext):
    fit_data = get_target_from_previous_or_self(context)
    if not isinstance(fit_data, nodes.NodeNG):
        raise ValueError("fit_data must be astroid.nodes.NodeNG")
    transform_data = context.guarantee.get_variable("target")
    transform_data = context.kwargs.get(transform_data)
    if not isinstance(transform_data, nodes.NodeNG):
        raise ValueError("transform_data must be astroid.nodes.NodeNG")
    fit_l2 = context.property_resolver.get_properties(node=fit_data, properties="l2_norm", column_name=context.target_column)
    transform_std = context.property_resolver.get_properties(
        node=transform_data, properties="std", column_name=context.target_column
    )
    new_l2 = fit_l2 / transform_std
    return new_l2


def train_test_split_row_count(context: GuaranteeCalculationContext):
    test_size = context.kwargs.get_const("test_size")
    if test_size is None:
        # This is taken from the sklearn docs.
        test_size = 0.25
    train_size = context.kwargs.get_const("train_size")
    if train_size is None:
        train_size = 1.0 - test_size
    if context.output_idx is None:
        raise ValueError("context.output_idx cannot be None when requesting row_count from train_test_split")
    source_dataset_idx = context.output_idx // 2
    is_train = context.output_idx % 2 == 0
    arrays = context.kwargs.get("arrays")
    source_dataset = arrays[source_dataset_idx]
    source_row_count = context.property_resolver.get_properties(
        node=source_dataset, properties="row_count", with_any_column=True
    )
    row_count = source_row_count * train_size if is_train else source_row_count * test_size
    row_count = int(numpy.ceil(row_count))
    return row_count
