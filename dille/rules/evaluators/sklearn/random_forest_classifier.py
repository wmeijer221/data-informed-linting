import astroid
import numpy as np
import itertools

from dille.rules.evaluator import RuleEvaluationContext


def no_large_max_features(context: RuleEvaluationContext) -> bool:
    max_features = context.kwargs.get_const('max_features')
    y = context.kwargs.get('y')
    column_count = context.property_helper.get_property_unsafe(
        y, 'column_count', None)
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.5
    reasonably_small = max_features < SOME_THRESHOLD * column_count
    no_wide_data = not proportional_feature_count(context)
    return reasonably_small and no_wide_data


def no_large_max_samples(context: RuleEvaluationContext) -> bool:
    max_samples = context.kwargs.get_const('max_samples')
    if max_samples is None:
        max_samples = 1.0
    y = context.kwargs.get('y')
    row_count = context.property_helper.get_property_unsafe(
        y, 'row_count', None)
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.8
    reasonably_small = max_samples > SOME_THRESHOLD * row_count
    return reasonably_small


def no_high_uniqueness(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get('y')
    nunique, row_count = context.property_helper.get_many_properties_unsafe(
        y, ['nunique', 'row_count'], None)
    # These thresholds are based on the sklearn implementation.
    MINIMUM_ROWS_THRESHOLD = 20
    UNIQUENESS_THRESHOLD = 0.5
    uniqueness = nunique / row_count
    low_enough = row_count <= MINIMUM_ROWS_THRESHOLD or uniqueness < UNIQUENESS_THRESHOLD
    return not low_enough


def active_tree_size_management(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get('y')
    row_count = context.property_helper.get_property_unsafe(
        y, 'row_count', None)
    SOME_THRESHOLD = 100_000
    if row_count < SOME_THRESHOLD:
        return True
    hyperparams = context.call_tracer.get_constructor_kwargs_of(
        context.call_node)
    # These were taken from sklearn docs.
    target_params = ["max_leaf_nodes", "max_depth", "min_samples_leaf"]
    is_managed = any(not hyperparams.is_default_kwarg(p)
                     for p in target_params)
    return is_managed


def proportional_feature_count(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get('y')
    column_count = context.property_helper.get_property_unsafe(
        y, 'column_count', None)
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 500
    if column_count < SOME_THRESHOLD:
        return True
    hyperparams = context.call_tracer.get_constructor_kwargs_of(
        context.call_node)
    max_features = hyperparams.get_const('max_features')
    MAPPING1 = {"sqrt": lambda x: np.sqrt(x),
                "log2": lambda x: np.log2(x),
                None: column_count}
    MAPPING2 = {int: lambda x: x, float: lambda x: x * column_count}
    if max_features in MAPPING1:
        f = MAPPING1.get(max_features)
        max_features = f(max_features)
    elif type(max_features) in MAPPING2:
        f = MAPPING2.get(type(max_features))
        max_features = f(type(max_features))
    max_features = np.ceil(max_features)
    mf_ratio = max_features / column_count
    # NOTE: I've got no real evidence for these thresholds.
    SOME_LB = 0.5
    SOME_UB = 0.7
    high_enough = SOME_LB <= mf_ratio and mf_ratio <= SOME_UB
    return high_enough


def low_feature_correlation(context: RuleEvaluationContext) -> bool:
    y = context.kwargs.get('y')
    corr_matrix = context.property_helper.get_property_unsafe(
        y, 'spearman', None)
    cols = corr_matrix.columns
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.8
    low_enough_pairwise = all(corr_matrix[col_a, col_b] < SOME_THRESHOLD
                              for col_a, col_b in itertools.combinations(cols, 2))
    if not low_enough_pairwise:
        return low_enough_pairwise
    vif_data = context.property_helper.get_property_unsafe(y, 'vif', None)
    # NOTE: I've got no real evidence for these thresholds.
    SOME_THRESHOLD = 5
    low_enough_vif = all(vif_data['VIF'] < SOME_THRESHOLD)
    return low_enough_vif
