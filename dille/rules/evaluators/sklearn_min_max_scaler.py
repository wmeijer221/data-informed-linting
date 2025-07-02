from collections.abc import Sequence

from dille.rules.evaluator import RuleEvaluationContext


def valid_feature_range(context: RuleEvaluationContext) -> bool:
    feature_range = context.kwargs.get_const("feature_range")
    if not isinstance(feature_range, Sequence) or len(feature_range) != 2:
        return False
    is_valid = feature_range[0] < feature_range[1]
    return is_valid
