from collections.abc import Mapping, Sequence
from numbers import Number
from enum import Enum

import astroid
import numpy
from pandas.api.types import is_numeric_dtype
from scipy import stats

from dille.rules.evaluator import RuleEvaluationContext
from dille.util.astroid.call_interface import extract_call_arguments_from_node
from dille.util.rules import dataframe_rule


def preserve_column_order(context: RuleEvaluationContext) -> bool:
    """
    Rule fails when the the columns in the data used in the input data the
    current method doesn't match the one specified a previous call.
    """

    my_source = context.kwargs.get("X")
    my_columns = context.property_helper.get_property_unsafe(
        my_source, "columns")

    other_method = context.rule.get_variable('other')
    other_call = context.call_tracer.get_last_call_of_type(
        context.call_node, other_method)
    other_kwargs = extract_call_arguments_from_node(other_call)
    other_source = other_kwargs.get("X")
    other_columns = context.property_helper.get_property_unsafe(
        other_source, "columns")

    # Compares the two
    if len(my_columns) != len(other_columns):
        return False
    for my, other in zip(my_columns, other_columns):
        if my != other:
            return False

    return True


def no_class_imbalance(context: RuleEvaluationContext) -> bool:
    target_class = "y"
    target_input = context.kwargs.get(target_class)
    value_counts = context.property_helper.get_property_unsafe(
        target_input, "value_counts")

    observed = list(value_counts.values)
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    max_p_value = context.rule.get_variable("max_p_value")
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
        # TODO: This does not generalize to multiclass issues.
        ratio = observed[0] / observed[1]
        if ratio < 1:
            ratio = 1 / ratio
        max_imbalance_ratio = context.rule.get_variable("max_imbalance_ratio")
        has_significant_difference = ratio >= max_imbalance_ratio

    uses_sample_weight = context.kwargs.get_const("sample_weight")
    uses_sample_weight = uses_sample_weight is not None

    # Evaluates whether the imbalance is properly accounted for.
    correct_balance_consideration = uses_sample_weight == has_significant_difference

    return correct_balance_consideration


def no_multiclass_support(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get("y")
    nunique = context.property_helper.get_property_unsafe(source, "nunique")
    is_multiclass = nunique > 2
    return not is_multiclass


def more_than_one_label(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get("y")
    nunique = context.property_helper.get_property_unsafe(source, "nunique")
    has_more_than_one_label = nunique > 1
    return has_more_than_one_label


def no_multi_output_support(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get("y")
    shape = context.property_helper.get_property_unsafe(source, "shape")
    is_1d = len(shape) == 1 or (len(shape) > 1 and shape[1] > 1)
    return is_1d


def no_missing_data(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get("X")
    cols = context.property_helper.get_property_unsafe(source, "columns")
    # TODO:Input data must not contain NaN, infinity, or missing values. Logistic regression requires complete data.

    for col in cols:
        hasna = context.property_helper.get_property_unsafe(
            source, "hasna", col)
        if hasna:
            return False
    return True


def require_shape(context: RuleEvaluationContext) -> bool:
    target_var = context.rule.get_variable("target")
    expected_length = context.rule.get_variable('length')
    if isinstance(expected_length, Sequence):
        assert len(expected_length) in {1, 2}
    if not isinstance(target_var, Sequence):
        target_var = [target_var]
    for var in target_var:
        var = context.kwargs.get(var)
        columns = context.property_helper.get_property_unsafe(var, "columns")
        first_col = columns[0]
        length = context.property_helper.get_property_unsafe(
            var, "shape", first_col)
        shape = (length[0], len(columns))
        shape = [ele for ele in shape if shape != 1]
        # TODO: Generalize `shape` to work for complete datasets, not just series.
        right_shape = len(shape) == expected_length
        if not right_shape:
            return False
    return True


def require_consistent_sample_size(context: RuleEvaluationContext) -> bool:
    data = context.kwargs.get("X")
    columns = context.property_helper.get_property_unsafe(data, "columns")
    first_col = columns[0]
    data_shape = context.property_helper.get_property_unsafe(
        data, "shape", first_col)
    labels = context.kwargs.get("y")
    label_shape = context.property_helper.get_property_unsafe(labels, "shape")
    same_row_count = data_shape[0] == label_shape[0]
    return same_row_count


def no_high_cardinality(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get("X")
    cols = context.property_helper.get_property_unsafe(source, "columns")
    max_cardinality = context.rule.get_variable("max_cardinality")
    for col in cols:
        nunique = context.property_helper.get_property_unsafe(
            source, "nunique", col)
        if nunique > max_cardinality:
            return False
    return True


@dataframe_rule(mn=None, mx=None)
def no_unequal_scales(
        context: RuleEvaluationContext,
        node: astroid.NodeNG,
        column: str,
        mn: Number | None,
        mx: Number | None
):
    l2_norm = context.property_helper.get_property_unsafe(
        node, "l2_norm", column)
    mn = l2_norm if mn is None else min(mn, l2_norm)
    mx = l2_norm if mx is None else max(mx, l2_norm)
    ratio = mx / mn if mn != 0 else float('inf')
    threshold = context.rule.get_variable('threshold')
    scale_inequality_is_low_enough = ratio < threshold
    return scale_inequality_is_low_enough, mn, mx


@dataframe_rule(mn=None, mx=None)
def no_unequal_ranges(
        context: RuleEvaluationContext,
        node: astroid.NodeNG,
        column: str,
        mn: Number | None,
        mx: Number | None
):
    _mn = context.property_helper.get_property_unsafe(node, "min", column)
    _mx = context.property_helper.get_property_unsafe(node, "max", column)
    has_equal_ranges = (mn is None or mx is None) or (_mn == mn and _mx == mx)
    mn = _mn if mn is None else min(_mn, mn)
    mx = _mx if mx is None else min(_mx, mx)
    return has_equal_ranges, mn, mx


def predict_data_cannot_be_sparse_when_fit_data_is_dense(context: RuleEvaluationContext) -> bool:
    # TODO: Implement this.
    raise NotImplementedError("Not Implemented")



@dataframe_rule()
def data_is_categorical(context: RuleEvaluationContext, node: astroid.NodeNG, column: str) -> bool:
    dtype = context.property_helper.get_property_unsafe(node, "dtype", column)
    is_numeric = is_numeric_dtype(dtype)
    return not is_numeric


def no_sparse_data(context: RuleEvaluationContext) -> bool:
    # TODO: Implement `no_sparse_data`, which is a typing rule at a dataset level, not at a column level.
    # source = context.kwargs.get("X")
    # issparse = context.property_helper.get_property_unsafe(source, "issparse")
    # return not issparse
    raise NotImplementedError("Not Implemented")


@dataframe_rule()
def is_numeric_data(context: RuleEvaluationContext, node: astroid.NodeNG, column: str) -> bool:
    dtype = context.property_helper.get_property_unsafe(node, "dtype", column)
    dtype = numpy.dtype(dtype)
    is_numeric = is_numeric_dtype(dtype)
    return is_numeric


def input_must_be_matrix(context: RuleEvaluationContext) -> bool:
    # TODO: I don't think this rule works, as the length of the shape is always 2?
    source = context.kwargs.get("X")
    columns = context.property_helper.get_property_unsafe(source, "columns")
    first = columns[0]
    first_shape = context.property_helper.get_property_unsafe(source, "shape", first)
    shape = (first_shape[0], len(columns))
    is_matrix = len(shape) == 2
    return is_matrix


@dataframe_rule()
def is_normally_distributed(context: RuleEvaluationContext, node: astroid.NodeNG, column: str) -> bool:
    # First check using Shapiro-Wilk test.
    shapiro_stats = context.property_helper.get_property_unsafe(
        node, "shapiro", column)
    p_value = shapiro_stats[1]
    max_p_value = context.rule.get_variable('max_p_value')
    is_normal = p_value <= max_p_value
    if is_normal:
        # Second check using Anderson-Darling test.
        anderson_stats = context.property_helper.get_property_unsafe(
            node, "anderson", column)
        p_value = _get_pvalue_from_anderson_results(anderson_stats)
        is_normal = p_value <= max_p_value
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


def no_constructor_hyperparameter_incompatibility(context: RuleEvaluationContext) -> bool:
    con_call = context.call_tracer.get_constructor_of(context.call_node)
    is_compatible = _has_expected_parameters(con_call, context)
    return is_compatible


def no_hyperparameter_incompatibility(context: RuleEvaluationContext) -> bool:
    is_compatible = _has_expected_parameters(context.call_node, context)
    return is_compatible


def _has_expected_parameters(call_node: astroid.Call, context: RuleEvaluationContext) -> bool:
    expected_hyperparameters = context.rule.get_variable("expected_hyperparameters")
    kwargs = extract_call_arguments_from_node(call_node)
    assert isinstance(expected_hyperparameters,
                      Mapping), "expected_hyperparameters in `variables` is not a mapping."
    for key, expected in expected_hyperparameters.items():
        got = kwargs.get_const(key)
        if isinstance(got, Enum):
            # TODO: We don't support Enums hyperparameters right now.
            continue
        if isinstance(expected, str):
            if got != expected:
                return False
        else:
            if got not in expected:
                return False
    return True


def require_within_integer_range(context: RuleEvaluationContext) -> bool:
    arg_key = context.rule.get_variable("argument")
    arg = context.kwargs.get(arg_key)
    _mn = context.property_helper.get_property_unsafe(arg, "min")
    _mx = context.property_helper.get_property_unsafe(arg, "max")
    mn_val = context.rule.get_variable('min_value')
    mx_value = context.rule.get_variable('max_value')
    if _mn >= mn_val and _mx <= mx_value:
        return True
    return False


def must_have_value(context: RuleEvaluationContext) -> bool:
    targ = context.rule.get_variable('target')
    targ = context.kwargs.get(targ)
    target_prop = context.rule.get_variable('property')
    required_value = context.rule.get_variable('required_value')
    cols = context.property_helper.get_property_unsafe(targ, "columns")
    for col in cols:
        value = context.property_helper.get_property_unsafe(
            targ, target_prop, col)
        if not value == required_value:
            return False
    return True
