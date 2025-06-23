import astroid

from dille.rules.evaluator import RuleEvaluationContext
from dille.util.rules import dataframe_rule


@dataframe_rule()
def no_high_correlation(context: RuleEvaluationContext, node: astroid.NodeNG, column: str) -> bool:
    spearman = context.property_helper.get_property_unsafe(
        node, 'spearman', column)
    # NOTE: p-value is not relevant here.
    max_correlation = context.rule.get_variable('max_correlation')
    for ele in spearman.keys():
        if abs(spearman[ele]) > max_correlation:
            return False
    return True
