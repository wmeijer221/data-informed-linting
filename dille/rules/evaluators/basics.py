from collections.abc import Sequence
import logging
from numbers import Number

import astroid.nodes as nodes
import numpy
from pandas.api.types import is_numeric_dtype
from scipy import stats

from dille.rules.evaluator import RuleEvaluationContext
from dille.astroid.enriched_kwargs import extract_call_arguments_from_call
from dille.rules.decorators import dataframe_rule
from dille.rules.evaluators.outliers import max_iqr_helper
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.exceptions.dille_exception import DilleException

logger = logging.getLogger(__name__)


def preserve_column_order(context: RuleEvaluationContext) -> bool:
    """
    Rule fails when the the columns in the data used in the input data the
    current method doesn't match the one specified a previous call.
    """

    target = context.rule.get_variable("target")
    my_source = context.kwargs.get(target)
    if not isinstance(my_source, nodes.NodeNG):
        raise ValueError("my_source must be astroid.nodes.NodeNG")
    my_columns = context.property_helper.get_properties(node=my_source, properties="columns")

    other_method = context.rule.get_variable("other")
    other_call = context.call_tracer.get_last_call_of_type(context.call_node, other_method)
    if other_call is None:
        raise ValueError("other_call cannot be None")
    other_kwargs = extract_call_arguments_from_call(other_call, context.data_tracer)
    other_target = context.rule.get_variable("other_target")
    other_source = other_kwargs.get(other_target)
    if not isinstance(other_source, nodes.NodeNG):
        raise ValueError("other_source must be astroid.nodes.NodeNG")
    other_columns = context.property_helper.get_properties(node=other_source, properties="columns")

    # Compares the two
    if len(my_columns) != len(other_columns):
        return False
    for my, other in zip(my_columns, other_columns):
        if my != other:
            return False
    return True


def no_class_imbalance(context: RuleEvaluationContext) -> bool:
    has_significant_difference = no_class_imbalance_without_mitigation(context)
    uses_sample_weight = context.kwargs.get_const("sample_weight")
    uses_sample_weight = uses_sample_weight is not None
    # Evaluates whether the imbalance is properly accounted for.
    correct_balance_consideration = uses_sample_weight == has_significant_difference
    return correct_balance_consideration


def no_class_imbalance_without_mitigation(context: RuleEvaluationContext) -> bool:
    target_class = context.rule.get_variable("target")
    target_input = context.kwargs.get(target_class)
    if not isinstance(target_input, nodes.NodeNG):
        raise ValueError("target_input must be astroid.nodes.NodeNG")
    value_counts = context.property_helper.get_properties(node=target_input, properties="value_counts")
    observed = list(value_counts.values)
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    max_p_value = context.rule.get_variable("max_p_value")
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
        # TODO: This does not generalize to multiclass issues.
        ratio = observed[0] / observed[1]
        if ratio < 1:
            # This flips the majority and minority classes, as we don't
            # know whether the first or the second entry is either.
            ratio = 1 / ratio
        max_imbalance_ratio = context.rule.get_variable("max_imbalance_ratio")
        has_significant_difference = ratio >= max_imbalance_ratio
        return has_significant_difference
    return False


def no_multiclass_support(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("target")
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError("source must be astroid.nodes.NodeNG")
    nunique = context.property_helper.get_properties(node=source, properties="nunique")
    is_multiclass = nunique > 2
    return not is_multiclass


def more_than_one_label(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("target")
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError("source must be astroid.nodes.NodeNG")
    nunique = context.property_helper.get_properties(node=source, properties="nunique")
    has_more_than_one_label = nunique > 1
    return has_more_than_one_label


def no_multi_output_support(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("target")
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError("source must be astroid.nodes.NodeNG")
    shape = context.property_helper.get_properties(node=source, properties="shape")
    is_1d = len(shape) == 1 or (len(shape) > 1 and shape[1] > 1)
    return is_1d


@dataframe_rule()
def no_missing_data(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    # TODO:Input data must not contain NaN, infinity, or missing values. Logistic regression requires complete data.
    hasna = context.property_helper.get_properties(node=node, properties="hasna", column_name=column)
    return not hasna


def require_shape(context: RuleEvaluationContext) -> bool:
    target_var = context.rule.get_variable("target")
    expected_length = context.rule.get_variable("length")
    if isinstance(expected_length, Sequence):
        if len(expected_length) not in {1, 2}:
            raise DilleException(f"Expected_length sequence must have len 1 or 2, got {len(expected_length)}")
    if not isinstance(target_var, Sequence):
        target_var = [target_var]
    for var in target_var:
        var = context.kwargs.get(var)
        if not isinstance(var, nodes.NodeNG):
            raise ValueError("var must be astroid.nodes.NodeNG")
        # TODO: This columns grab is unnecessary?
        columns = context.property_helper.get_properties(node=var, properties="columns")
        first_col = columns[0]
        length = context.property_helper.get_properties(node=var, properties="shape", column_name=first_col)
        shape = (length[0], len(columns))
        shape = [ele for ele in shape if ele != 1]
        # TODO: Generalize `shape` to work for complete datasets, not just series.
        right_shape = len(shape) == expected_length
        if not right_shape:
            return False
    return True


def require_consistent_sample_size(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("target")
    data = context.kwargs.get(target)
    if not isinstance(data, nodes.NodeNG):
        raise ValueError("data must be astroid.nodes.NodeNG")
    data_shape = context.property_helper.get_properties(node=data, properties="shape")
    other_target = context.rule.get_variable("other_target")
    labels = context.kwargs.get(other_target)
    if not isinstance(labels, nodes.NodeNG):
        raise ValueError("labels must be astroid.nodes.NodeNG")
    label_shape = context.property_helper.get_properties(node=labels, properties="shape")
    same_row_count = data_shape[0] == label_shape[0]
    return same_row_count


@dataframe_rule()
def no_high_cardinality(context: RuleEvaluationContext, source: nodes.NodeNG, column: str) -> bool:
    max_cardinality = context.rule.get_variable("max_cardinality")
    nunique = context.property_helper.get_properties(node=source, properties="nunique", column_name=column)
    is_small_enough = nunique <= max_cardinality
    return is_small_enough


def no_high_dimensionality(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("target")
    target = context.kwargs.get(target)
    if not isinstance(target, nodes.NodeNG):
        raise ValueError("target must be astroid.nodes.NodeNG")
    cols = context.property_helper.get_properties(node=target, properties="columns")
    col_count = len(cols)
    shape = context.property_helper.get_properties(node=target, properties="shape")
    rows = shape[0]
    fts_ratio = col_count / rows
    threshold = context.rule.get_variable("threshold")
    is_low_enough = fts_ratio < threshold
    return is_low_enough


@dataframe_rule(mn=None, mx=None)
def no_unequal_scales(context: RuleEvaluationContext, node: nodes.NodeNG, column: str, mn: Number | None, mx: Number | None):
    l2_norm = context.property_helper.get_properties(node=node, properties="l2_norm", column_name=column)
    mn = l2_norm if mn is None else min(mn, l2_norm)
    mx = l2_norm if mx is None else max(mx, l2_norm)
    ratio = mx / mn if mn != 0 else float("inf")
    threshold = context.rule.get_variable("threshold")
    scale_inequality_is_low_enough = ratio < threshold
    return scale_inequality_is_low_enough, mn, mx


@dataframe_rule(mn=None, mx=None)
def no_unequal_ranges(context: RuleEvaluationContext, node: nodes.NodeNG, column: str, mn: Number | None, mx: Number | None):
    _mn, _mx = context.property_helper.get_properties(node=node, properties=["min", "max"], column_name=column)
    has_equal_ranges = (mn is None or mx is None) or (_mn == mn and _mx == mx)
    mn = _mn if mn is None else min(_mn, mn)
    mx = _mx if mx is None else min(_mx, mx)
    return has_equal_ranges, mn, mx


def predict_data_cannot_be_sparse_when_fit_data_is_dense(context: RuleEvaluationContext) -> bool:
    # TODO: Implement this.
    raise DilleNotImplementedError("predict_data_cannot_be_sparse_when_fit_data_is_dense")


@dataframe_rule()
def data_is_categorical(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    dtype = context.property_helper.get_properties(node=node, properties="dtype", column_name=column)
    is_numeric = is_numeric_dtype(dtype)
    return not is_numeric


def no_sparse_data(context: RuleEvaluationContext) -> bool:
    # TODO: Implement `no_sparse_data`, which is a typing rule at a dataset level, not at a column level.
    # source = context.kwargs.get("X")
    # issparse = context.property_helper.get_property_unsafe(source, "issparse")
    # return not issparse
    raise DilleNotImplementedError("no_sparse_data")


@dataframe_rule()
def is_numeric_data(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    dtype = context.property_helper.get_properties(node=node, properties="dtype", column_name=column)
    dtype = numpy.dtype(dtype)
    is_numeric = is_numeric_dtype(dtype)
    return is_numeric


def input_must_be_matrix(context: RuleEvaluationContext) -> bool:
    # TODO: I don't think this rule works, as the length of the shape is always 2?
    target = context.rule.get_variable("target")
    source = context.kwargs.get(target)
    if not isinstance(source, nodes.NodeNG):
        raise ValueError("source must be astroid.nodes.NodeNG")
    columns = context.property_helper.get_properties(node=source, properties="columns")
    # TODO: This first column thing is redundant
    first = columns[0]
    first_shape = context.property_helper.get_properties(node=source, properties="shape", column_name=first)
    shape = (first_shape[0], len(columns))
    is_matrix = len(shape) == 2
    return is_matrix


@dataframe_rule()
def is_normally_distributed(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    # First check using normal test.
    normaltest_stats = context.property_helper.get_properties(node=node, properties="normaltest", column_name=column)
    norm_p_value = normaltest_stats[1]
    max_p_value = context.rule.get_variable("max_p_value")
    is_normal = norm_p_value <= max_p_value
    if is_normal:
        has_outliers = max_iqr_helper(context, node, column)
        if not has_outliers:
            # Second check using Anderson-Darling test, if there are no outliers.
            anderson_stats = context.property_helper.get_properties(node=node, properties="anderson", column_name=column)
            and_p_value = _get_pvalue_from_anderson_results(anderson_stats)
            # Applying bonferroni correction as we're doing two tests on the same data.
            is_normal = and_p_value <= (max_p_value / 2) and norm_p_value <= (max_p_value / 2)
    return is_normal


def _get_pvalue_from_anderson_results(anderson_results) -> float:
    """Returns the pvalue corresponding to the Anderson results."""
    stat, critical_values, significance_level = anderson_results
    best_pvalue = 100
    for thresh, pvalue in zip(critical_values, significance_level):
        if stat < thresh:
            break
        best_pvalue = pvalue
    best_pvalue /= 100
    return best_pvalue


def require_within_integer_range(context: RuleEvaluationContext) -> bool:
    arg_key = context.rule.get_variable("argument")
    arg = context.kwargs.get(arg_key)
    if not isinstance(arg, nodes.NodeNG):
        raise ValueError("arg must be astroid.nodes.NodeNG")
    _mn, _mx = context.property_helper.get_properties(node=arg, properties=["min", "max"])
    mn_val = context.rule.get_variable("min_value")
    mx_value = context.rule.get_variable("max_value")
    if _mn >= mn_val and _mx <= mx_value:
        return True
    return False


@dataframe_rule()
def require_greater_than(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    prop_key = context.rule.get_variable("property")
    threshold = context.rule.get_variable("threshold")
    prop = context.property_helper.get_properties(node=node, properties=prop_key, column_name=column)
    high_enough = prop > threshold
    return high_enough


@dataframe_rule()
def require_less_than(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    prop_key = context.rule.get_variable("property")
    threshold = context.rule.get_variable("threshold")
    prop = context.property_helper.get_properties(node=node, properties=prop_key, column_name=column)
    low_enough = prop < threshold
    return low_enough


@dataframe_rule()
def require_between(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    prop_key = context.rule.get_variable("property")
    bounds = context.rule.get_variable("threshold")
    if len(bounds) != 2:
        raise DilleException("Variable threshold must specify lower and upper bound as an array.")
    lower, upper = bounds
    prop = context.property_helper.get_properties(node=node, properties=prop_key, column_name=column)
    low_enough = prop > lower and prop < upper
    return low_enough


@dataframe_rule()
def must_have_value(context: RuleEvaluationContext, target: nodes.NodeNG, column: str) -> bool:
    # TODO: Check if this actually works.
    target_prop = context.rule.get_variable("property")
    required_value = context.rule.get_variable("required_value")
    value = context.property_helper.get_properties(node=target, properties=target_prop, column_name=column)
    is_correct_value = value == required_value
    return is_correct_value


def no_unseen_classes(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("target")
    target = context.kwargs.get(target)
    if not isinstance(target, nodes.NodeNG):
        raise ValueError("target bust be astroid.nodes.NodeNG")
    other = context.rule.get_variable("other")
    other_call = context.call_tracer.get_last_call_of_type(context.call_node, other)
    if other_call is None:
        raise ValueError("other_call cannot be None")
    other_kwargs = extract_call_arguments_from_call(other_call, context.data_tracer)
    other_target = context.rule.get_variable("other_target")
    other_target = other_kwargs.get(other_target)
    if not isinstance(other_target, nodes.NodeNG):
        raise ValueError("other_target bust be astroid.nodes.NodeNG")
    my_unique = context.property_helper.get_properties(node=target, properties="unique")
    other_unique = context.property_helper.get_properties(node=other_target, properties="unique")
    my_unique = set(my_unique)
    sym_diff = my_unique.symmetric_difference(other_unique)
    is_same = len(sym_diff) == 0
    return is_same


def always_fails(_: RuleEvaluationContext) -> bool:
    return False


def always_passes(_: RuleEvaluationContext) -> bool:
    return True


def not_implemented_yet(context_: RuleEvaluationContext) -> bool:
    logger.warning(f"Evaluating rule {context_.rule.id}, which has no implemented evaluator yet.")
    return True


def stub(_: RuleEvaluationContext) -> bool:
    raise DilleException(
        "Invalid rule evaluation. You're running the empty stub."
        "Are you sure you do not want to use `not_implemented_yet` instead?"
    )


def is_not_a_constant(context: RuleEvaluationContext) -> bool:
    """
    This is a helper method that returns true when te specified target
    parameter cannot be resolved to a constant.
    """
    target_parameter = context.rule.get_variable("target_parameter")
    try:
        const = context.kwargs.get_const(target_parameter)
    except Exception as ex:
        # We silently fail here, as the range of inputs we can get here is endless.
        # We'll just assume that anything that cannot be resolved is not constant.
        logger.error(("Tried and failed to resolve constant", context, ex))
        return True
    is_const = const is not None
    return is_const
