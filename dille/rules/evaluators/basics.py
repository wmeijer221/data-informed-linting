import logging

import pandas as pd
from scipy.stats import chisquare

from dille.config import get_setting, ConfigKeys
from dille.rules.properties.property import DataProperty
from dille.rules.properties.property_container import PropertyContainer
from dille.rules.evaluation import EvaluationContext
from dille.util.astroid_utils import build_kwargs

logger = logging.getLogger(__name__)

# TODO: There's lots of boilerplate in these methods (loading properties from data etc.)
# This should be minimized somehow.


def no_multiclass_support(context: EvaluationContext) -> bool:
    """This rule fails if the the algorithms predicts a multiclass feature."""
    label_key = context.rule.variables["labels"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    unique_classes = properties.get_or_calculate(
        calculate=data.dataset.nunique)
    is_multiclass = unique_classes.value[label_key] > 2
    return not is_multiclass


def no_multi_output_support(context: EvaluationContext) -> bool:
    label_key = context.rule.variables["labels"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    shape = properties.get_or_calculate(
        calculate=pd.DataFrame.shape, self=data.dataset)
    is_multi_dimensional = shape.value[1] > 1
    return not is_multi_dimensional


def no_missing_data(context: EvaluationContext) -> bool:
    """This rule fails if the dataset has NaN in any of its columns."""
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    # NOTE: This is only a limited means to test missing data.
    # What about poorly imputed data (e.g., when it's 0 or "")?
    # What about `pandas.options.use_inf_as_na`?
    chain = [(data.dataset.isna, {}),
             (pd.DataFrame.any, {}),
             (pd.Series.any, {})]
    has_missing_data = properties.get_or_calculate_from_chain(calculate_chain=chain)
    # def hasna(data: pd.DataFrame): return data.isna().any().any()
    # has_missing_data = properties.get_or_calculate(
    # calculate=hasna, data=data.dataset)
    return not has_missing_data.value


def no_high_cardinality(context: EvaluationContext) -> bool:
    # TODO: the only rule that uses this is `SKRFF003` which is a rule on a property.
    # We don't support properties yet.
    logger.warning("NotImplementedWarning: `no_high_cardinality`.")
    return True


def no_class_imbalance(context: EvaluationContext) -> bool:
    """Fails when the dataset is statistically significantly imbalanced and the `sample_weight`
    is not used, or when it is while there is no statistically significant imbalance."""
    # TODO: This method should consider sample_weights in the .fit() call but also those passed to the __init__() method.

    # Collects label dataset properties
    label_key = context.rule.variables["labels"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties

    # NOTE: This is possible, but it's crazy strict.
    # Determines whether there is an imbalance using Chi2.
    value_counts = properties[PropertyKey.ValueCounts]
    observed = value_counts.values
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = chisquare(observed, f_exp=expected)
    max_p_value = get_setting(ConfigKeys.PValue)
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
        value_counts = properties[PropertyKey.ValueCounts]
        ratio = value_counts[0] / value_counts[1]
        if ratio < 1:
            ratio = 1 / ratio
        has_significant_difference = ratio >= 1.65

    # Evaluates whether the imbalance is properly accounted for.
    # Is true when there is an imbalance and the sample_weight is used.
    uses_sample_weight = "sample_weight" in kwargs
    correct_balance_consideration = uses_sample_weight == has_significant_difference
    return correct_balance_consideration


def no_unequal_scales(context: EvaluationContext) -> bool:
    """Failes if the numeric features in the dataset do not have a similar scale according to L2 norms."""
    # Loads properties
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties

    # Calculates the difference in scale by taking the ratio between the
    # largest and smallest L2 norm in the dataset.
    l2_norms = properties[PropertyKey.L2Norms]
    mn = min(l2_norms)
    mx = max(l2_norms)
    ratio = mx / mn

    # Checks if the ratio is within the threshold.
    l2_scale_threshold = context.rule.threshold if context.rule.threshold else 10
    scale_inequality_is_low_enough = ratio < l2_scale_threshold

    return scale_inequality_is_low_enough


def no_unequal_ranges(context: EvaluationContext) -> bool:
    """Fails if the numeric features in the dataset are not exactly the same range."""
    # Loads properties
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties

    # Calculates the difference in scale by taking the ratio between the
    # largest and smallest L2 norm in the dataset.
    minima = properties[PropertyKey.Min]
    same_minimum = all(mn == minima.iloc[0] for mn in minima.iloc[1:])
    maxima = properties[PropertyKey.Max]
    same_maximum = all(mx == maxima.iloc[0] for mx in maxima.iloc[1:])
    same_range = same_minimum and same_maximum
    return same_range


def predict_data_cannot_be_sparse_when_fit_data_is_dense(context: EvaluationContext) -> bool:
    # TODO: implement this once we have support for evaluating previous function calls.

    my_data_key = context.rule.variables["dataset"]
    my_properties = get_my_properties(context, my_data_key)
    my_is_sparse = my_properties[PropertyKey.IsSparse]

    fit_call = context.call_tracer.get_last_related_call(
        context.evaluated_ast_node, method_name="fit")
    other_key = "other_dataset" if "other_dataset" in context.rule.variables else "dataset"
    other_data_key = context.rule.variables[other_key]
    other_kwargs = build_kwargs(fit_call, context.rule.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_name, fit_call)
    other_properties = other_data.properties
    other_is_sparse = other_properties[PropertyKey.IsSparse]

    is_compatible = other_is_sparse == my_is_sparse
    return is_compatible


def no_sparse_data(context: EvaluationContext) -> bool:
    """The rule fails when the evaluated dataset is sparse."""
    # TODO: There is currently no way for the dataset to be sparse.
    # This is not supported in the data loader.
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(
        labels_name, context.evaluated_ast_node)
    properties = data.properties
    is_sparse = properties[PropertyKey.IsSparse]
    return not is_sparse


def is_numeric_data(context: EvaluationContext) -> bool:
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    is_numeric = properties[PropertyKey.IsNumeric]
    all_numeric = all(is_numeric)
    return all_numeric


def input_must_be_matrix(context: EvaluationContext) -> bool:
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    shape = properties[PropertyKey.Shape]
    has_two_dims = len(shape) == 2
    no_empty_dims = all(ele > 0 for ele in shape)
    is_matrix = has_two_dims and no_empty_dims
    return is_matrix
