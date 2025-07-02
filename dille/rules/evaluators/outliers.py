import astroid

from dille.rules.evaluator import RuleEvaluationContext
from dille.util.rules import dataframe_rule


@dataframe_rule()
def max_iqr(context: RuleEvaluationContext, target: astroid.NodeNG, column: str) -> bool:
    iqr_ratio = context.rule.get_variable('iqr_ratio')
    mn, mx, q25, q75 = context.property_helper.get_many_properties_unsafe(
        target, ['min', 'max', 'q25', 'q75'], column)
    iqr = (q75 - q25) * iqr_ratio
    lower = q25 - iqr
    if mn < lower:
        return False
    upper = q75 + iqr
    if mx > upper:
        return False
    return True
