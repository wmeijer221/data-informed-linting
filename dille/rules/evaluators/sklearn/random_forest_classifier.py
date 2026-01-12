import numpy as np
import itertools

from dille.rules.evaluator import RuleEvaluationContext
from dille.astroid.enriched_kwargs import EnrichedKwargs, extract_call_arguments_from_call
from dille.tracing.pipeline_extracter import PipelineExtracter


def _map_max_features_to_number(max_features: str | int | float | None, column_count: int) -> int:
    """Helper method to parse the max_features hyperparameter to a number."""
    MAPPING1 = {"sqrt": lambda x: np.sqrt(x),
                "log2": lambda x: np.log2(x),
                None: column_count}
    MAPPING2 = {int: lambda x: x, float: lambda x: x * column_count}
    if max_features in MAPPING1:
        f = MAPPING1.get(max_features)
        max_features = f(column_count)
    elif type(max_features) in MAPPING2:
        f = MAPPING2.get(type(max_features))
        max_features = f(type(max_features))
    max_features = int(np.ceil(max_features))
    return max_features


def no_large_max_features(context: RuleEvaluationContext) -> bool:
    hyperparams = context.call_tracer.get_constructor_kwargs_of(
        context.call_node)
    max_features = hyperparams.get_const('max_features')
    y = context.kwargs.get('y')
    column_count = context.property_helper.get_property_unsafe(
        y, 'column_count', None)
    max_features = _map_max_features_to_number(max_features, column_count)
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.5
    reasonably_small = max_features < SOME_THRESHOLD * column_count
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 500
    no_wide_data = column_count < SOME_THRESHOLD
    return reasonably_small and no_wide_data


def no_large_max_samples(context: RuleEvaluationContext) -> bool:
    hyperparams = context.call_tracer.get_constructor_kwargs_of(
        context.call_node)
    max_samples = hyperparams.get_const('max_samples')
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
    max_features = _map_max_features_to_number(max_features, column_count)
    mf_ratio = max_features / column_count
    # NOTE: I've got no real evidence for these thresholds.
    SOME_LB = 0.5
    SOME_UB = 0.7
    high_enough = SOME_LB <= mf_ratio and mf_ratio <= SOME_UB
    return high_enough


def low_feature_correlation(context: RuleEvaluationContext) -> bool:
    x = context.kwargs.get('X')
    corr_matrix = dict()
    columns = context.property_helper.get_property_unsafe(x, 'columns', None)
    for feature in columns:
        corr = context.property_helper.get_property_unsafe(
            x, 'spearman', feature)
        corr_matrix[feature] = corr
    # NOTE: I've got no real evidence for this threshold.
    SOME_THRESHOLD = 0.8
    low_enough_pairwise = all(corr_matrix[col_a][col_b] < SOME_THRESHOLD
                              for col_a, col_b in itertools.combinations(columns, 2))
    return low_enough_pairwise
    # TODO: Interesting follow-up, but it doesn't work with the way we currently handle upstream columns.
    # if not low_enough_pairwise:
    #     return low_enough_pairwise
    # vif_data = context.property_helper.get_property_unsafe(x, 'vif', None)
    # # NOTE: I've got no real evidence for these thresholds.
    # SOME_THRESHOLD = 5
    # low_enough_vif = all(vif_data['VIF'] < SOME_THRESHOLD)
    # return low_enough_vif

import logging 
logger = logging.getLogger(__name__)

def identical_train_an_test_pipelines(context: RuleEvaluationContext) -> bool:
    xtest = context.kwargs.get('X')
    last_fit = context.call_tracer.get_last_call_of_type(
        context.call_node, 'sklearn.ensemble.RandomForestClassifier.fit')
    fit_kwargs: EnrichedKwargs = extract_call_arguments_from_call(
        last_fit, context.data_tracer, set_defaults=False)
    xtrain = fit_kwargs.get('X')
    pe = PipelineExtracter(context.data_tracer)
    train_pipeline = pe.extract_for(xtrain)
    test_pipeline = pe.extract_for(xtest)
    # q = context.property_helper.get_property_unsafe_from_any_column(xtrain, GEN_TRACE_KEY)
    # train_trace = context.property_helper.get_trace(xtrain)
    # test_trace = context.property_helper.get_trace(xtest)
    logger.info(train_pipeline)
    logger.info(test_pipeline)
    pass
