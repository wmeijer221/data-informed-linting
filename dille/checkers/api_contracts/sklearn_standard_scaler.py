from dille.checkers.api_contracts.rule_evaluation import EvaluationContext
from dille.util.astroid_utils import build_kwargs
from dille.checkers.properties.supported import PropertyKey


def preserve_column_order_between_predict_and_transform(context: EvaluationContext) -> bool:

    my_data_key = context.rule.variables["dataset"]
    kwargs = build_kwargs(context.evaluated_ast_node, context.rule.parameters)
    my_data_name = kwargs[my_data_key]
    my_data = context.dataset_tracker.get_properties(
        my_data_name, context.evaluated_ast_node)
    my_properties = my_data.properties
    my_columns = my_properties[PropertyKey.Columns]

    # predict_call =
    fit_call = [call for call in context.call_tracer.get_trace_from_call(
        context.evaluated_ast_node) if call.full_name.endswith(".fit")]
    fit_call = fit_call[-1]
    other_key = 'other_dataset' if 'other_dataset' in context.rule.variables else 'dataset'
    other_data_key = context.rule.variables[other_key]
    other_data = context.dataset_tracker.get_properties(
        other_data_key, fit_call)
    other_properties = other_data.properties
    other_columns = other_properties[PropertyKey.Columns]

    if len(my_columns) != len(other_columns):
        return False
    for my, other in zip(my_columns, other_columns):
        if my != other:
            return False

    return True
