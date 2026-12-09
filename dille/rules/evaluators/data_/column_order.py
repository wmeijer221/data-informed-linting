import logging
from collections.abc import Sequence

from astroid import nodes

from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext

logger = logging.getLogger(__name__)


def preserve_column_order(
    context: RuleEvaluationContext, target: str, other_methods: str | Sequence[str], other_target: str
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    current = kwargs.get_node(keyword=target)
    if not isinstance(current, nodes.NodeNG):
        raise TypeError(f"{target} must be an astroid node")
    current_columns = context.state.property_resolver.get_property(node=current, property="columns", prop_type=list[str])

    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, other_methods)
    if fit_call is None:
        raise DilleException(f"Could not find any previous call matching {other_methods}")
    fit_kwargs = context.state.node_kwarg_resolver.get(fit_call)
    fitted_data = fit_kwargs.get_node(keyword=other_target)
    if not isinstance(fitted_data, nodes.NodeNG):
        raise TypeError(f"{other_target} in the fitted call must be an astroid node")
    fitted_columns = context.state.property_resolver.get_property(node=fitted_data, property="columns", prop_type=list[str])
    return list(current_columns) == list(fitted_columns)
