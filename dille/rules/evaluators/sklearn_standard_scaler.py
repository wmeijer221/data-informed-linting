from collections.abc import Sequence
from typing import Tuple
from scipy import stats
import numpy
from numbers import Number
import pandas as pd

from dille.config import get_setting, ConfigKeys
from dille.rules.evaluator import RuleEvaluationContext


def preserve_column_order_between_predict_and_transform(context: RuleEvaluationContext) -> bool:
    """
    Rule fails when the the columns in the data used in the input data of the `fit` do
    not match the columns in the input data of the `predict` method.
    """

    # # TODO: This can probably be moved to the basic rules at some point.
    



    # # Grabs data for predict call.
    # my_data_key = context.rule.variables["dataset"]
    # kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    # my_data_name = kwargs[my_data_key]
    # my_data = context.dataset_tracker.get_properties(
    #     my_data_name, context.evaluated_ast_node)
    # my_properties = my_data.properties
    # my_columns = my_properties.get_or_calculate(
    #     key_suffix="columns", calculate=pd.DataFrame.columns, self=my_data.dataset
    # ).value

    # # Grabs data for fit call.
    # fit_call = context.call_tracer.get_last_related_call(
    #     context.evaluated_ast_node, method_name="fit")
    # other_key = "other_dataset" if "other_dataset" in context.rule.variables else "dataset"
    # other_data_key = context.rule.variables[other_key]
    # other_kwargs = build_kwargs(fit_call, context.rule.parameters)
    # other_data_name = other_kwargs[other_data_key]
    # other_data = context.dataset_tracker.get_properties(
    #     other_data_name, fit_call)
    # other_properties = other_data.properties
    # other_columns = other_properties.get_or_calculate(
    #     key_suffix="columns", calculate=pd.DataFrame.columns, self=other_data.dataset
    # ).value

    # # Compares the two
    # if len(my_columns) != len(other_columns):
    #     return False
    # for my, other in zip(my_columns, other_columns):
    #     if my != other:
    #         return False

    return True


def mean_and_variance_are_similar(context: RuleEvaluationContext) -> bool:
    # def get_mean_std_n(data: Data):
    #     properties = data.properties
    #     mean = properties.get_or_calculate(
    #         key_suffix="mean", calculate=pd.DataFrame.mean, self=data.dataset).value
    #     variance = properties.get_or_calculate(
    #         key_suffix="std", calculate=pd.DataFrame.std, self=data.dataset).value
    #     shape = properties.get_or_calculate(
    #         key_suffix="shape", calculate=pd.DataFrame.shape, self=data.dataset).value
    #     n = shape[0]
    #     return mean, variance, n

    # # My properties.

    # my_data_key = "X"
    # kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    # my_data_name = kwargs[my_data_key]
    # my_data = context.dataset_tracker.get_properties(
    #     my_data_name, context.evaluated_ast_node)
    # my_mean, my_std, my_n = get_mean_std_n(my_data)

    # # other properties.
    # fit_call = context.call_tracer.get_last_related_call(
    #     context.evaluated_ast_node, method_name="fit")
    # other_kwargs = build_kwargs(fit_call, context.rule.parameters)
    # other_data_name = other_kwargs[my_data_key]
    # other_data = context.dataset_tracker.get_properties(
    #     other_data_name, fit_call)
    # other_mean, other_std, other_n = get_mean_std_n(other_data)

    # # StandardScaler does scaling column-wise, so we test each column separately.
    # results = many_column_aggregate_t_test(
    #     my_mean, my_std, my_n, other_mean, other_std, other_n)
    # p_threshold = get_setting(ConfigKeys.PValue)

    # is_significantly_different = any(
    #     p_value <= p_threshold for _, p_value in results)

    # return not is_significantly_different
    return True


def many_column_aggregate_t_test(
    means1, stds1, n1: Number, means2, stds2, n2: Number
) -> Sequence[Tuple[Number, Number]]:
    """
    Performs a column-wise t-test using precomputed aggregate
    statistics and returns the results.
    """
    results = list()
    for mean1, std1, mean2, std2 in zip(means1, stds1, means2, stds2):
        t_stat, p_value = aggregate_t_test(mean1, std1, n1, mean2, std2, n2)
        entry = (t_stat, p_value)
        results.append(entry)
    return results


def aggregate_t_test(
    mean1: Number, std1: Number, n1: Number, mean2: Number, std2: Number, n2: Number
) -> Tuple[Number, Number]:
    """
    Performs a t-test using precomputed aggregate
    statistics and returns the results.
    """
    se1 = std1**2 / n1
    se2 = std2**2 / n2
    t_stat = (mean1 - mean2) / numpy.sqrt(se1 + se2)

    df_num = (se1 + se2) ** 2
    df_den = (se1**2) / (n1 - 1) + (se2**2) / (n2 - 1)
    df = df_num / df_den

    p_value = 2 * stats.t.sf(abs(t_stat), df)

    return t_stat, p_value
