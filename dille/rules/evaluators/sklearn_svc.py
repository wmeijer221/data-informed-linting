from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.basics import no_multiclass_support
from dille.util.astroid.call_interface import extract_call_arguments_from_node


def sklearn_svm_SVC_fit_multiclass_ovr(context: RuleEvaluationContext) -> bool:
    """Fails when the constructor specifies break ties with decision function ovr,
    when dealing with a multiclass problem."""

    constructor = context.call_tracer.get_constructor_of(context.call_node)
    con_kwargs = extract_call_arguments_from_node(constructor)
    tie_breaking = con_kwargs.get_const('break_ties')
    shape = con_kwargs.get_const('decision_function_shape')
    if not (tie_breaking and shape == 'ovr'):
        return True
    result = no_multiclass_support(context)
    return result


def increase_cache_size(context: RuleEvaluationContext) -> bool:
    """Fails when the estimated amount of required cache memory is larger than the set amount."""
    constructor = context.call_tracer.get_constructor_of(context.call_node)
    con_kwargs = extract_call_arguments_from_node(constructor)
    set_cache = con_kwargs.get_const('cache_size')

    source = context.kwargs.get('X')
    # shape = context.property_helper.get_property_unsafe(source, 'shape')
    # feature_count = shape[1]
    cols = context.property_helper.get_property_unsafe(source, 'columns')
    feature_count = len(cols)
    # NOTE: This is a rough approximation.
    approx_memory_needed = (feature_count**2 * 8) / (1024**2)
    need_more_cache = approx_memory_needed > set_cache
    return not need_more_cache


def require_square_matrix(context: RuleEvaluationContext) -> bool:
    source = context.kwargs.get('X')
    shape = context.property_helper.get_property_unsafe(source, "shape")
    is_matrix = len(shape) == 2 and shape[0] == shape[1]
    return is_matrix
