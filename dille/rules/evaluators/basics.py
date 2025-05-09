import logging

import numpy as np
import pandas as pd
from scipy import stats, sparse

from dille.config import get_setting, ConfigKeys
from dille.rules.evaluation import EvaluationContext
from dille.rules.evaluators.helpers.scipy_stats_anderson import (
    calculate_anderson_for_all_columns,
    get_pvalue_from_anderson_results,
)
from dille.rules.evaluators.helpers.scipy_stats_shapiro import calculate_shapiro_for_all_columns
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
        key_suffix="nunique", calculate=pd.DataFrame.nunique, self=data.dataset
    ).value
    is_multiclass = any(ele > 2 for ele in unique_classes)
    return not is_multiclass


def no_multi_output_support(context: EvaluationContext) -> bool:
    label_key = context.rule.variables["labels"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    shape = properties.get_or_calculate(key_suffix="shape", calculate=pd.DataFrame.shape, self=data.dataset).value
    is_multi_dimensional = shape[1] > 1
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
    chain = [(pd.DataFrame.isna, {"self": data.dataset}), pd.DataFrame.any, pd.Series.any]
    has_missing_data = properties.get_or_calculate_from_chain(key_suffix="hasna", calculate_chain=chain).value
    return not has_missing_data


def no_high_cardinality(context: EvaluationContext) -> bool:
    # is_categorical = data_is_categorical(context)
    # # TODO: We make the assumpion that if it's categorical, the cardinality is low.
    # # This is not true by definition.
    # if is_categorical:
    #     return True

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
    value_counts = properties.get_or_calculate(
        key_suffix="value_counts", calculate=pd.DataFrame.value_counts, self=data.dataset
    ).value
    observed = list(value_counts)
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    max_p_value = get_setting(ConfigKeys.PValue)
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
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
    l2_norms = properties.get_or_calculate(key_suffix="norm", calculate=np.linalg.norm, x=data.dataset, axis=0).value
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
    minima = properties.get_or_calculate(key_suffix="min", calculate=pd.DataFrame.min, self=data.dataset).value
    same_minimum = all(mn == minima[0] for mn in minima[1:])
    maxima = properties.get_or_calculate(key_suffix="max", calculate=pd.DataFrame.max, self=data.dataset).value
    same_maximum = all(mx == maxima[0] for mx in maxima[1:])
    same_range = same_minimum and same_maximum
    return same_range


def predict_data_cannot_be_sparse_when_fit_data_is_dense(context: EvaluationContext) -> bool:
    my_data_key = context.rule.variables["dataset"]

    # Evaluate predict
    my_kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    my_labels_name = my_kwargs[my_data_key]
    my_data = context.dataset_tracker.get_properties(my_labels_name)
    my_properties = my_data.properties
    my_is_sparse = my_properties.get_or_calculate(
        key_suffix="issparse", calculate=sparse.issparse, x=my_data.dataset
    ).value

    # Evaluate fit
    fit_call = context.call_tracer.get_last_related_call(context.evaluated_ast_node, method_name="fit")
    other_key = "other_dataset" if "other_dataset" in context.rule.variables else "dataset"
    other_data_key = context.rule.variables[other_key]
    other_kwargs = build_kwargs(fit_call, context.rule.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(other_data_name, fit_call)
    other_properties = other_data.properties
    other_is_sparse = other_properties.get_or_calculate(
        key_suffix="issparse", calculate=sparse.issparse, x=other_data.dataset
    ).value

    # Compare
    is_compatible = other_is_sparse == my_is_sparse
    return is_compatible


def no_sparse_data(context: EvaluationContext) -> bool:
    """The rule fails when the evaluated dataset is sparse."""
    # TODO: There is currently no way for the dataset to be sparse.
    # This is not supported in the data loader.
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name, context.evaluated_ast_node)
    properties = data.properties
    is_sparse = properties.get_or_calculate(key_suffix="issparse", calculate=sparse.issparse, x=data.dataset).value
    return not is_sparse


def is_numeric_data(context: EvaluationContext) -> bool:
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    chain = [(pd.DataFrame.select_dtypes, {"self": data.dataset, "include": "number"}), pd.DataFrame.shape]
    numeric_dtype_shape = properties.get_or_calculate_from_chain(key_suffix="is_numeric", calculate_chain=chain).value
    df_shape = properties.get_or_calculate(key_suffix="shape", calculate=pd.DataFrame.shape, self=data.dataset).value
    all_numeric = df_shape[1] == numeric_dtype_shape[1]
    return all_numeric


def input_must_be_matrix(context: EvaluationContext) -> bool:
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties
    shape = properties.get_or_calculate(key_suffix="shape", calculate=pd.DataFrame.shape, self=data.dataset).value
    has_two_dims = len(shape) == 2
    no_empty_dims = all(ele > 0 for ele in shape)
    is_matrix = has_two_dims and no_empty_dims
    return is_matrix


def is_normally_distributed(context: EvaluationContext) -> bool:
    """
    Uses the Anderson and the Shapiro test to evaluate whether the
    inputted data is normally distributed. This rule fails if the
    results of either test does not meet the set p-value criteria.
    """
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties

    pvalue_threshold = get_setting(ConfigKeys.PValue)

    # Tests with shapiro's test.
    shapiro_stats = properties.get_or_calculate(
        key_suffix="shapiro", calculate=calculate_shapiro_for_all_columns, data=data, nan_policy="omit"
    ).value
    for _, pvalue in shapiro_stats.values():
        is_normal = pvalue <= pvalue_threshold
        if not is_normal:
            return False

    # Tests with anderson's test.
    anderson_stats = properties.get_or_calculate(
        key_suffix="anderson_norm", calculate=calculate_anderson_for_all_columns, data=data, dist="norm"
    ).value
    for stat in anderson_stats.values():
        pvalue = get_pvalue_from_anderson_results(stat)
        is_normal = pvalue <= pvalue_threshold
        if not is_normal:
            return False

    return True


def data_is_categorical(context: EvaluationContext) -> bool:
    """
    This rule fails if the inputted data is not categorical.
    """
    label_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    labels_name = kwargs[label_key]
    data = context.dataset_tracker.get_properties(labels_name)
    properties = data.properties

    def all_features_are_categorical(filtered_features: pd.DataFrame) -> bool:
        is_categorical = filtered_features.shape[1] == df_shape[1]
        return is_categorical

    chain = [
        (
            pd.DataFrame.select_dtypes,
            {
                # TODO: We include `object` because that's used for strings, but we really shouldn't allow that.
                "include": ["category", "object", "character", "integer", "bool", "datetime"],
                "self": data.dataset,
            },
        ),
        all_features_are_categorical,
    ]
    categorical_features = properties.get_or_calculate_from_chain(
        key_suffix="all_features_are_categorical", calculate_chain=chain
    ).value
    df_shape = properties.get_or_calculate(key_suffix="shape", calculate=pd.DataFrame.shape, self=data.dataset).value
    is_categorical = categorical_features.shape[1] == df_shape[1]
    return is_categorical
