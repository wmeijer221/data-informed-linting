import pandas as pd

from dille.rules.evaluation import EvaluationContext
from dille.util.astroid_utils import build_kwargs


def preserve_column_order_between_predict_and_transform(context: EvaluationContext) -> bool:
    """
    Rule fails when the the columns in the data used in the input data of the `fit` do
    not match the columns in the input data of the `predict` method.
    """

    # TODO: This can probably be moved to the basic rules at some point.

    # Grabs data for predict call.
    my_data_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    my_data_name = kwargs[my_data_key]
    my_data = context.dataset_tracker.get_properties(
        my_data_name, context.evaluated_ast_node)
    my_properties = my_data.properties
    my_columns = my_properties.get_or_calculate(
        key_suffix="columns",
        calculate=pd.DataFrame.columns,
        self=my_data.dataset).value

    # Grabs data for fit call.
    fit_call = context.call_tracer.get_last_related_call(
        context.evaluated_ast_node, method_name="fit")
    other_key = "other_dataset" if "other_dataset" in context.rule.variables else "dataset"
    other_data_key = context.rule.variables[other_key]
    other_kwargs = build_kwargs(fit_call, context.rule.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_name, fit_call)
    other_properties = other_data.properties
    other_columns = other_properties.get_or_calculate(
        key_suffix="columns",
        calculate=pd.DataFrame.columns,
        self=other_data.dataset).value

    # Compares the two
    if len(my_columns) != len(other_columns):
        return False
    for my, other in zip(my_columns, other_columns):
        if my != other:
            return False

    return True
