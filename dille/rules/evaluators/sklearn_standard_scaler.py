import astroid

from dille.config import get_setting, ConfigKeys
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.stats import aggregate_t_test


def mean_and_variance_are_similar(context: RuleEvaluationContext) -> bool:
    my_source = context.kwargs.get('X')

    other = context.rule.variables['other']
    other_source = context.call_tracer.get_last_call_of_type(
        context.call_node, other)

    def __get_mean_std_n(source: astroid.NodeNG, column: str):
        mean = context.property_helper.get_property_unsafe(
            source, 'mean', column)
        std = context.property_helper.get_property_unsafe(
            source, 'std', column)
        shape = context.property_helper.get_property_unsafe(
            source, 'shape', column)
        n = shape[0]
        return mean, std, n

    min_p_value = get_setting(ConfigKeys.PValue)

    columns = context.property_helper.get_property_unsafe(my_source, 'columns')
    for col in columns:
        mean, std, n = __get_mean_std_n(my_source, col)
        omean, ostd, on = __get_mean_std_n(other_source, col)
        _, p = aggregate_t_test(mean, std, n, omean, ostd, on)
        if p < min_p_value:
            return False
    return True
