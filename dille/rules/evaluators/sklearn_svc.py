import astroid.nodes as nodes

from dille.astroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.basics import no_multiclass_support


def sklearn_svm_SVC_fit_multiclass_ovr(context: RuleEvaluationContext) -> bool:
    """Fails when the constructor specifies break ties with decision function ovr,
    when dealing with a multiclass problem."""

    constructor = context.call_tracer.get_constructor_of(context.call_node)
    con_kwargs = build_enriched_kwargs_from_call(constructor, context.data_tracer)
    tie_breaking = con_kwargs.get_const("break_ties")
    shape = con_kwargs.get_const("decision_function_shape")
    if not (tie_breaking and shape == "ovr"):
        return True

    # Checks if the fit was done on a multiclass problem.
    fit_call = context.call_tracer.get_last_call_of_type(context.call_node, "sklearn.svm.SVC.fit")
    fit_kwargs = build_enriched_kwargs_from_call(fit_call, context.data_tracer)
    sub_context = RuleEvaluationContext(
        context.property_resolver, fit_call, context.call_tracer, context.data_tracer, context.rule, fit_kwargs
    )
    result = no_multiclass_support(sub_context)
    return result


def increase_cache_size(context: RuleEvaluationContext) -> bool:
    """Fails when the estimated amount of required cache memory is larger than the set amount."""
    constructor = context.call_tracer.get_constructor_of(context.call_node)
    con_kwargs = build_enriched_kwargs_from_call(constructor, context.data_tracer)
    set_cache = con_kwargs.get_const("cache_size")
    # TODO: the rule definition specifies a limit; is this used?

    source = context.kwargs.get("X")
    # shape = context.property_helper.get_property_unsafe(source, 'shape')
    # feature_count = shape[1]
    if not isinstance(source, nodes.NodeNG):
        raise ValueError("source must be astroid.nodes.NodeNG")
    cols = context.property_resolver.get_properties(node=source, properties="columns")
    feature_count = len(cols)
    # NOTE: This is a rough approximation.
    approx_memory_needed = (feature_count**2 * 8) / (1024**2)
    need_more_cache = approx_memory_needed > set_cache
    return not need_more_cache


def require_square_matrix(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get("X")
    if not isinstance(source, nodes.NodeNG):
        raise ValueError("source must be astroid.nodes.NodeNG")
    shape = context.property_resolver.get_properties(node=source, properties="shape")
    is_matrix = len(shape) == 2 and shape[0] == shape[1]
    return is_matrix
