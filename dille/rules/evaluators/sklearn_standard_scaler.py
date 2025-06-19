import astroid

from dille.rules.evaluator import RuleEvaluationContext
from dille.util.astroid.call_interface import extract_call_arguments_from_node
from dille.util.stats import aggregate_t_test


def mean_and_variance_are_similar(context: RuleEvaluationContext) -> bool:
    data = context.rule.variables['target']
    my_source = context.kwargs.get(data)

    other = context.rule.variables["other"]
    other_call = context.call_tracer.get_last_call_of_type(context.call_node, other)
    other_kwargs = extract_call_arguments_from_node(other_call)
    other_data = context.rule.variables['other_target']
    other_source = other_kwargs.get(other_data)

    def __get_mean_std_n(source: astroid.NodeNG, column: str):
        mean = context.property_helper.get_property_unsafe(source, "mean", column)
        std = context.property_helper.get_property_unsafe(source, "std", column)
        shape = context.property_helper.get_property_unsafe(source, "shape", column)
        n = shape[0]
        return mean, std, n

    min_p_value = context.rule.variables['min_p_value']

    columns = context.property_helper.get_property_unsafe(my_source, "columns")
    other_columns = context.property_helper.get_property_unsafe(other_source, "columns")
    shared_cols = set(columns).intersection(other_columns)
    for col in shared_cols:
        mean, std, n = __get_mean_std_n(my_source, col)
        omean, ostd, on = __get_mean_std_n(other_source, col)
        _, p = aggregate_t_test(mean, std, n, omean, ostd, on)
        if p < min_p_value:
            return False
    return True
