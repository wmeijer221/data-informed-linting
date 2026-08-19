import astroid.nodes as nodes

from dille.rules.decorators import dataframe_rule
from dille.rules.evaluator import RuleEvaluationContext


@dataframe_rule()
def max_iqr(context: RuleEvaluationContext, target: nodes.NodeNG, column: str) -> bool:
    res = max_iqr_helper(context, target, column)
    return res


def max_iqr_helper(context: RuleEvaluationContext, target: nodes.NodeNG, column: str) -> bool:
    iqr_ratio = context.rule.get_variable("iqr_ratio")
    mn, mx, q25, q75 = context.property_resolver.get_properties(
        node=target, properties=["min", "max", "q25", "q75"], column_name=column
    )
    iqr = (q75 - q25) * iqr_ratio
    lower = q25 - iqr
    if mn < lower:
        return False
    upper = q75 + iqr
    if mx > upper:
        return False
    return True
