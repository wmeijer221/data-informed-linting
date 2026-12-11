import math
from collections.abc import Sequence
from numbers import Number
from typing import Any, Tuple

import astroid.nodes as nodes
import numpy
from pandas.api.types import is_numeric_dtype
from scipy import stats

from dille.exceptions.dille_exception import DilleException
from dille.rules.dataframe_rule import dataframe_rule
from dille.rules.evaluator import RuleEvaluationContext

# The imbalance ratio (the size of the largest class divided by that of the smallest class) from which classes are
# imbalanced. Fernández et al. (2008, Section 5) call a ratio between 1.5 and 3 a low imbalance, and the KEEL imbalanced
# data repository follows them. (see A. Fernández et al. 2008. A study of the behaviour of linguistic fuzzy rule based
# classification systems in the framework of imbalanced data-sets. Fuzzy Sets and Systems 159(18).)
IMBALANCE_RATIO_THRESHOLD = 1.5


def no_unequal_cardinalities_by_entropy(
    context: RuleEvaluationContext, *, data_parameter: str, equality_threshold: float
) -> bool:
    """
    Passes when the features have similar numbers of split points. A feature with `n` distinct values has `n - 1`
    split points, and each feature's share of all split points is the chance that a split chosen uniformly at random
    belongs to it. The Shannon entropy of these shares, normalised by its maximum (the logarithm of the number of
    features), is Pielou's evenness index (Pielou 1966). It is 1 when all features have the same number of split points
    and approaches 0 when one feature has nearly all of them. The features are deemed equal enough when this normalised
    entropy exceeds `equality_threshold`. Features with fewer than two distinct values have no split points and are
    left out.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    data_argument = kwargs.get(keyword=data_parameter)
    columns = context.state.property_resolver.get_property(data_argument, property="columns", prop_type=list[str])
    if len(columns) == 1:
        # If there is only one feature, there is no bias.
        return True
    n_splits = list()
    for column in columns:
        cardinality = context.state.property_resolver.get_property(data_argument, property="nunique", column_name=column)
        feature_splits = cardinality - 1
        # A feature with fewer than two distinct values (e.g., a constant column) has no split point, so a tree never
        # selects it and it cannot bias the feature importance. It is left out, as its share of 0 has no logarithm.
        if feature_splits < 1:
            continue
        n_splits.append(feature_splits)
    if len(n_splits) <= 1:
        # With at most one feature that can be split on, there are no cardinalities to be unequal.
        return True
    total_splits = sum(n_splits)
    p_feature_is_selected = [feature_splits / total_splits for feature_splits in n_splits]
    entropy = -sum(p * math.log(p) for p in p_feature_is_selected)
    n_features = len(n_splits)
    equality = entropy / math.log(n_features)
    equal_enough = equality > equality_threshold
    return equal_enough


def no_unequal_cardinalities_by_random_chance(
    context: RuleEvaluationContext,
    *,
    data_parameter: str,
    threshold_problematic_chance: float,
    p_random_split_beats_signal: float,
) -> bool:
    """
    We calculate the probability of bias by observing how likely it is
    that a random split from an uninformative feature (assuming the current
    feature is uninformative) is picked over a decision point of an informative
    feature. We determine the likelihood of the random split "beating" the
    informative split using `p_random_split_beats_signal`, which is repeated
    for every decision point in the uninformative feature. If the probability
    of picking the random split is greater than `threshold_problematic_chance`
    we deem it problematic.
    """

    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    data_argument = kwargs.get(keyword=data_parameter)
    columns = context.state.property_resolver.get_property(data_argument, property="columns", prop_type=list[str])
    lowest_cardinality = 9999999999999999
    highest_cardinality = 0
    for column in columns:
        cardinality = context.state.property_resolver.get_property(data_argument, property="nunique", column_name=column)
        lowest_cardinality = min(lowest_cardinality, cardinality)
        highest_cardinality = max(highest_cardinality, cardinality)

    # NOTE: conceptually, this would be the number of splits for categorical data
    # however, sklearn's solution only works on numbers, hence why we define it as n - 1.
    # min_possible_splits = (2 ** (lowest_cardinality - 1)) - 1
    # max_possible_splits = (2 ** (highest_cardinality - 1)) - 1
    min_possible_splits = lowest_cardinality - 1
    max_possible_splits = highest_cardinality - 1

    n_excess_splits = max(0, max_possible_splits - min_possible_splits)
    try:
        prob_of_selection_by_chance = 1.0 - math.pow((1.0 - p_random_split_beats_signal), n_excess_splits)
    except OverflowError:
        # If the cardinality is incredibly high, the math.pow function can no longer
        # parse the number to a float because it's too big. At the same time, this
        # means that the number of decision points of a particular feature is huge,
        # which is exactly what we are looking for anyway, so we just use the constant
        # probability of 1.
        prob_of_selection_by_chance = 1.0

    is_problematic = prob_of_selection_by_chance >= threshold_problematic_chance
    return not is_problematic


def no_high_uniqueness(
    context: RuleEvaluationContext, *, data_parameter: str, minimum_rows_threshold: int, uniqueness_threshold: float
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    labels = kwargs.get(keyword=data_parameter)
    if not isinstance(labels, nodes.NodeNG):
        raise TypeError("labels must be astroid.nodes.NodeNG")
    nunique, row_count = context.state.property_resolver.get_properties(
        node=labels, properties=["nunique", "row_count"], with_any_column=True
    )
    uniqueness = nunique / row_count
    low_enough = row_count <= minimum_rows_threshold or uniqueness < uniqueness_threshold
    return low_enough


def no_class_imbalance(
    context: RuleEvaluationContext, *, data_parameter: str, max_p_value: float, max_imbalance: float
) -> bool:
    has_significant_difference = no_class_imbalance_without_mitigation(
        context, target=data_parameter, max_p_value=max_p_value, max_imbalance_ratio=max_imbalance
    )
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    # TODO: `get_const` raises when `sample_weight` is not a constant, which it almost never is; checking
    # `not kwargs.is_default_kwarg(keyword="sample_weight")` would avoid this (#91).
    uses_sample_weight = kwargs.get_const(keyword="sample_weight")
    uses_sample_weight = uses_sample_weight is not None
    # Evaluates whether the imbalance is properly accounted for.
    correct_balance_consideration = uses_sample_weight == has_significant_difference
    return correct_balance_consideration


def no_class_imbalance_without_mitigation(
    context: RuleEvaluationContext, *, target: str, max_p_value: float, max_imbalance_ratio: float
) -> bool:
    target_class = target
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    target_input = kwargs.get(keyword=target_class)
    if not isinstance(target_input, nodes.NodeNG):
        raise TypeError("target_input must be astroid.nodes.NodeNG")
    value_counts = context.state.property_resolver.get_property(
        node=target_input, property="value_counts", with_any_column=True
    )
    # A class without samples (e.g., after under-sampling it away) is absent from the data the estimator is fitted on.
    observed = [count for count in value_counts.values() if count > 0]
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    has_significant_difference = p_value < max_p_value
    if not has_significant_difference:
        # The class counts do not significantly deviate from a uniform distribution, so the classes are balanced.
        return False

    # The largest ratio among all pairs of classes is the ratio between the largest and the smallest class, so any
    # pair exceeds the threshold exactly when this pair does. This avoids comparing all O(n^2) pairs of classes.
    imbalance_ratio = max(observed) / min(observed)
    has_imbalance = imbalance_ratio >= max_imbalance_ratio
    return has_imbalance


@dataframe_rule()
def no_missing_data(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
    # TODO: Infinite values are invalid input as well, but only missing values are checked.
    hasna = context.state.property_resolver.get_property(node=data_argument, property="hasna", column_name=column)
    return not hasna


@dataframe_rule()
def no_high_pairwise_spearman_correlation(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, max_correlation_threshold: float
) -> bool:
    corr = context.state.property_resolver.get_property(node=data_argument, property="spearman", column_name=column)
    # A NaN coefficient is undefined (e.g., for a constant column, or one that a guarantee adds without values), which is
    # no evidence of a high correlation. The strength of a correlation is the magnitude of its coefficient: a negative
    # correlation is as strong as the positive one of the same magnitude.
    low_enough_pairwise = all(
        abs(val) < max_correlation_threshold
        for compared_column, val in corr.items()
        if compared_column != column and not math.isnan(val)
    )
    return low_enough_pairwise
    # TODO: Interesting follow-up, but it doesn't work with the way we currently handle upstream columns.
    # if not low_enough_pairwise:
    #     return low_enough_pairwise
    # vif_data = context.property_helper.get_property_unsafe(x, 'vif', None)
    # SOME_THRESHOLD = 5
    # low_enough_vif = all(vif_data['VIF'] < SOME_THRESHOLD)
    # return low_enough_vif


@dataframe_rule()
def no_high_cardinality(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, max_cardinality: int) -> bool:
    unique_count = context.state.property_resolver.get_property(node=data_argument, property="nunique", column_name=column)
    return unique_count <= max_cardinality


@dataframe_rule()
def data_is_categorical(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
    dtype = context.state.property_resolver.get_property(node=data_argument, property="dtype", column_name=column)
    return not is_numeric_dtype(dtype)


@dataframe_rule()
def is_numeric_data(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
    dtype = context.state.property_resolver.get_property(node=data_argument, property="dtype", column_name=column)
    return is_numeric_dtype(numpy.dtype(dtype))


@dataframe_rule()
def column_property_greater_than(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, property_name: str, threshold: int | float
) -> bool:
    value = context.state.property_resolver.get_property(node=data_argument, property=property_name, column_name=column)
    return value > threshold


@dataframe_rule()
def column_property_less_than(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, property_name: str, threshold: int | float
) -> bool:
    value = context.state.property_resolver.get_property(node=data_argument, property=property_name, column_name=column)
    return value < threshold


@dataframe_rule()
def column_property_equals(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, property_name: str, expected_value: Any
) -> bool:
    value = context.state.property_resolver.get_property(node=data_argument, property=property_name, column_name=column)
    return value == expected_value


def no_multiclass_support(context: RuleEvaluationContext, target: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    unique_count = context.state.property_resolver.get_property(node=source, property="nunique", with_any_column=True)
    return unique_count <= 2


def no_multi_output_support(context: RuleEvaluationContext, target: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    shape = context.state.property_resolver.get_property(node=source, property="shape")
    return len(shape) == 1 or shape[1] == 1


def more_than_one_label(context: RuleEvaluationContext, target: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    unique_count = context.state.property_resolver.get_property(node=source, property="nunique", with_any_column=True)
    return unique_count > 1


def require_shape(context: RuleEvaluationContext, target: str | list[str], length: int) -> bool:
    targets = [target] if isinstance(target, str) else target
    for parameter in targets:
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)
        source = kwargs.get(keyword=parameter)
        if not isinstance(source, nodes.NodeNG):
            raise TypeError(f"{parameter} must be an astroid node")
        shape = context.state.property_resolver.get_property(node=source, property="shape")
        effective_shape = tuple(size for size in shape if size != 1)
        if len(effective_shape) != length:
            return False
    return True


def require_property_greater_than(
    context: RuleEvaluationContext, target: str, property_name: str, threshold: int | float
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    value = context.state.property_resolver.get_property(node=source, property=property_name, with_any_column=True)
    return value > threshold


def require_property_less_than(context: RuleEvaluationContext, target: str, property_name: str, threshold: int | float) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    value = context.state.property_resolver.get_property(node=source, property=property_name, with_any_column=True)
    return value < threshold


def require_consistent_sample_size(context: RuleEvaluationContext, target: str, other_target: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    data = kwargs.get(keyword=target)
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    labels = kwargs.get(keyword=other_target)
    if not isinstance(data, nodes.NodeNG) or not isinstance(labels, nodes.NodeNG):
        raise TypeError("Data and label parameters must be astroid nodes")
    data_shape = context.state.property_resolver.get_property(node=data, property="shape")
    label_shape = context.state.property_resolver.get_property(node=labels, property="shape")
    return data_shape[0] == label_shape[0]


def no_high_dimensionality(context: RuleEvaluationContext, target: str, threshold: float) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    columns, shape = context.state.property_resolver.get_properties(node=source, properties=["columns", "shape"])
    return len(columns) / shape[0] < threshold


def input_must_be_matrix(context: RuleEvaluationContext, target: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=target)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    shape = context.state.property_resolver.get_property(node=source, property="shape")
    return len(shape) == 2


def require_within_integer_range(context: RuleEvaluationContext, argument: str, min_value: int, max_value: int) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get(keyword=argument)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{argument} must be an astroid node")
    minimum, maximum = context.state.property_resolver.get_properties(node=source, properties=["min", "max"])
    return minimum >= min_value and maximum <= max_value


@dataframe_rule(mn=None, mx=None)
def no_unequal_scales(
    data_argument: nodes.NodeNG,
    column: str,
    context: RuleEvaluationContext,
    mn: Number | None,
    mx: Number | None,
    threshold: float,
) -> tuple[bool, Number, Number]:
    l2_norm = context.state.property_resolver.get_property(node=data_argument, property="l2_norm", column_name=column)
    mn = l2_norm if mn is None else min(mn, l2_norm)
    mx = l2_norm if mx is None else max(mx, l2_norm)
    ratio = mx / mn if mn != 0 else float("inf")
    return ratio < threshold, mn, mx


@dataframe_rule(mn=None, mx=None)
def no_unequal_ranges(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, mn: Number | None, mx: Number | None
) -> tuple[bool, Number, Number]:
    current_min, current_max = context.state.property_resolver.get_properties(
        node=data_argument, properties=["min", "max"], column_name=column
    )
    ranges_match = (mn is None or mx is None) or (current_min == mn and current_max == mx)
    mn = current_min if mn is None else min(current_min, mn)
    mx = current_max if mx is None else max(current_max, mx)
    return ranges_match, mn, mx


def _max_iqr_for_column(context: RuleEvaluationContext, target: nodes.NodeNG, column: str, iqr_ratio: float) -> bool:
    minimum, maximum, q25, q75 = context.state.property_resolver.get_properties(
        node=target, properties=["min", "max", "q25", "q75"], column_name=column
    )
    iqr = (q75 - q25) * iqr_ratio
    return minimum >= q25 - iqr and maximum <= q75 + iqr


@dataframe_rule()
def max_iqr(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, iqr_ratio: float) -> bool:
    return _max_iqr_for_column(context, data_argument, column, iqr_ratio)


@dataframe_rule()
def is_normally_distributed(
    data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, max_p_value: float
) -> bool:
    """
    Passes when the column is approximately normally distributed. Both tests used here have
    normality as their null hypothesis, so a column only fails when normality is rejected.
    D'Agostino-Pearson's normaltest becomes overly sensitive for large samples, so its rejection
    is double-checked with Anderson-Darling; the column fails only when both tests reject normality.
    """
    normaltest = context.state.property_resolver.get_property(node=data_argument, property="normaltest", column_name=column)
    normal_p_value = normaltest[1]
    if normal_p_value > max_p_value:
        # normaltest cannot reject normality, so the column is considered normal.
        return True

    anderson = context.state.property_resolver.get_property(node=data_argument, property="anderson", column_name=column)
    statistic, critical_values, significance_levels = anderson
    # Anderson-Darling rejects normality at `max_p_value` when the statistic reaches the critical value
    # of any significance level at or below `max_p_value`.
    anderson_rejects_normality = False
    for critical_value, significance_level in zip(critical_values, significance_levels):
        if significance_level / 100 <= max_p_value and statistic >= critical_value:
            anderson_rejects_normality = True
            break
    is_normal = not anderson_rejects_normality
    return is_normal


def mean_and_variance_are_similar(
    context: RuleEvaluationContext,
    target: str,
    other_methods: str | Sequence[str],
    other_target: str,
    min_p_value: float,
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    current = kwargs.get(keyword=target)
    if not isinstance(current, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")

    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = context.state.node_kwarg_resolver.get(fit_call)
    fitted_data = fit_kwargs.get(keyword=other_target)
    if not isinstance(fitted_data, nodes.NodeNG):
        raise TypeError(f"{other_target} in the fitted call must be an astroid node")

    columns = context.state.property_resolver.get_property(node=current, property="columns")
    fitted_columns = context.state.property_resolver.get_property(node=fitted_data, property="columns")
    for column in set(columns).intersection(fitted_columns):
        mean, std, shape = context.state.property_resolver.get_properties(
            node=current, properties=["mean", "std", "shape"], column_name=column
        )
        fit_mean, fit_std, fit_shape = context.state.property_resolver.get_properties(
            node=fitted_data, properties=["mean", "std", "shape"], column_name=column
        )
        _, p_value = _aggregate_t_test(mean, std, shape[0], fit_mean, fit_std, fit_shape[0])
        if float(p_value) < min_p_value:
            return False
    return True


def _aggregate_t_test(
    mean1: Number, std1: Number, n1: Number, mean2: Number, std2: Number, n2: Number
) -> Tuple[Number, Number]:
    """
    Performs a t-test using precomputed aggregate
    statistics and returns the results.
    """

    se1 = std1**2 / n1
    se2 = std2**2 / n2
    se = se1 + se2
    if se != 0:
        t_stat = (mean1 - mean2) / numpy.sqrt(se)
    else:
        t_stat = 0

    df_num = se**2
    df_den = (se1**2) / (n1 - 1) + (se2**2) / (n2 - 1)
    if df_den != 0:
        df = df_num / df_den
        p_value = 2 * stats.t.sf(abs(t_stat), df)
    else:
        p_value = 1

    return t_stat, p_value


def no_unseen_classes(
    context: RuleEvaluationContext, target: str, other_methods: str | Sequence[str], other_target: str
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    current = kwargs.get(keyword=target)
    if not isinstance(current, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = context.state.node_kwarg_resolver.get(fit_call)
    fitted_labels = fit_kwargs.get(keyword=other_target)
    if not isinstance(fitted_labels, nodes.NodeNG):
        raise TypeError(f"{other_target} in the fitted call must be an astroid node")
    current_classes = context.state.property_resolver.get_property(node=current, property="unique", with_any_column=True)
    fitted_classes = context.state.property_resolver.get_property(node=fitted_labels, property="unique", with_any_column=True)
    return set(current_classes) == set(fitted_classes)
