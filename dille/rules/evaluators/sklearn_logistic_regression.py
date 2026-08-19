import astroid.nodes as nodes

from dille.rules.decorators import dataframe_rule
from dille.rules.evaluator import RuleEvaluationContext


@dataframe_rule()
def no_high_correlation(context: RuleEvaluationContext, node: nodes.NodeNG, column: str) -> bool:
    spearman = context.property_resolver.get_properties(node=node, properties="spearman", column_name=column)
    # NOTE: p-value is not relevant here.
    max_correlation = context.rule.get_variable("max_correlation")
    for ele in spearman.keys():
        if abs(spearman[ele]) > max_correlation:
            return False
    return True
