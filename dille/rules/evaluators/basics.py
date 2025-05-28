from scipy import stats

from dille.config import get_setting, ConfigKeys
from dille.rules.evaluator import RuleEvaluator


def no_class_imbalance(context: RuleEvaluator.RuleEvaluationContext) -> bool:
    target_class = "y"
    target_input = context.kwargs.get(target_class)
    value_counts = context.property_helper.get_property_unsafe(
        target_input, 'value_counts')

    observed = list(value_counts)
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = stats.chisquare(observed, f_exp=expected)
    max_p_value = get_setting(ConfigKeys.PValue)
    has_significant_difference = p_value < max_p_value
    if has_significant_difference:
        ratio = value_counts[0] / value_counts[1]
        if ratio < 1:
            ratio = 1 / ratio
        has_significant_difference = ratio >= 1.65

    uses_sample_weight = context.kwargs.get_const('sample_weight')
    uses_sample_weight = uses_sample_weight is not None

    # Evaluates whether the imbalance is properly accounted for.
    correct_balance_consideration = uses_sample_weight == has_significant_difference

    return correct_balance_consideration
