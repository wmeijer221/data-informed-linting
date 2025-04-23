from dille.checkers.api_contracts.rule_evaluation import EvaluationContext
from dille.util.astroid_utils import build_kwargs
from dille.checkers.properties.supported import PropertyKey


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
    my_columns = my_properties[PropertyKey.Columns]

    # Grabs data for fit call.
    fit_call = [call for call in context.call_tracer.get_trace_from_call(
        context.evaluated_ast_node) if call.full_name.endswith(".fit")]
    fit_call = fit_call[-1]
    other_key = 'other_dataset' if 'other_dataset' in context.rule.variables else 'dataset'
    other_data_key = context.rule.variables[other_key]
    other_kwargs = build_kwargs(
        fit_call, context.rule.parameters)
    other_data_name = other_kwargs[other_data_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_name, fit_call)
    other_properties = other_data.properties
    other_columns = other_properties[PropertyKey.Columns]

    # Compares the two
    if len(my_columns) != len(other_columns):
        return False
    for my, other in zip(my_columns, other_columns):
        if my != other:
            return False

    return True
