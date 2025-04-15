"""
Implements the supported contracts for the sklearn.svc library.
"""

from dille.checkers.api_contracts.rule import EvaluationContext
from dille.checkers.properties.supported import PropertyKey
from dille.util.astroid_utils import build_kwargs


# TODO: A lot of these rules can be directly translated to: SVC, NuSVC, SVR, NuSVR, LinearSVC, LinearSVR and OneClassSVM

def sklearn_svm_SVC_fit_multiclass_ovr(context: EvaluationContext) -> bool:
    # TODO: implement this once we have support for evaluating constructor arguments.
    return True


def high_dimensionality_requires_linear_kernel(context: EvaluationContext) -> bool:
    """Fails when the kernel is set to linear and the number of features in the dataset exceeds the threshold."""
    # TODO: implement this once we have support for evaluating constructor arguments.

    trace = context.call_tracer.get_trace_from_call(context.evaluated_ast_node)
    if not trace:
        # If we can't evaluate the trace, we won't enforce the rule.
        return True

    contstructor = trace[0]
    kwargs = {kw.arg: kw.value.value for kw in contstructor.keywords}

    if not ('kernel' in kwargs and kwargs['kernel'] == 'linear'):
        # The rule doesn't apply.
        return True

    # Figures out dimensionality
    kwargs = build_kwargs(context.evaluated_ast_node,
                          context.rule.parameter_keys)
    dataset_name = kwargs['X']
    properties = context.dataset_tracker.get_properties_of(dataset_name)
    dimensions = properties[PropertyKey.Dimensionality]
    feature_count = dimensions[1]

    # Evaluates dimensionality
    threshold = context.rule.threshold.default if context.rule.threshold else 50
    few_enough_features = feature_count < threshold

    return few_enough_features


def increase_cache_size(context: EvaluationContext) -> bool:
    """Fails when the estimated amount of required cache memory is larger than the set amount."""
    trace = context.call_tracer.get_trace_from_call(context.evaluated_ast_node)
    if not trace:
        # If we can't evaluate the trace, we won't enforce the rule.
        return True

    contstructor = trace[0]
    kwargs = {kw.arg: kw.value.value for kw in contstructor.keywords}

    set_kernel = kwargs['kernel'] if 'kernel' in kwargs else "rbf"
    if set_kernel not in {"rbf", "poly", "sigmoid"}:
        # The rule doesn't apply.
        return True

    set_cache = kwargs['cache_size'] if 'cache_size' in kwargs else 200

    kwargs = build_kwargs(context.evaluated_ast_node,
                          context.rule.parameter_keys)
    dataset_name = kwargs['X']
    properties = context.dataset_tracker.get_properties_of(dataset_name)
    dimensions = properties[PropertyKey.Dimensionality]
    feature_count = dimensions

    # TODO: feature_count[0] is not representative at all for the size of the dataset.
    # It's calculated based on a subsampled dataset, not the complete one.
    approx_memory_needed = (feature_count[0] ** 2 * 8) / (1024 ** 2)

    need_more_cache = approx_memory_needed > set_cache
    return not need_more_cache


def require_square_matrix(context: EvaluationContext) -> bool:
    # TODO: Implementing this requires auxiliary knowledge about the input data.
    return True

    # trace = context.call_tracer.get_trace_from_call(context.evaluated_ast_node)
    # if not trace:
    #     # If we can't evaluate the trace, we won't enforce the rule.
    #     return True

    # contstructor = trace[0]
    # kwargs = {kw.arg: kw.value.value for kw in contstructor.keywords}

    # if not ('kernel' in kwargs and kwargs['kernel'] == 'precomputed'):
    #     # The rule doesn't apply.
    #     return True

    # # Figures out dimensionality
    # kwargs = build_kwargs(context.evaluated_ast_node,
    #                       context.rule.parameter_keys)
    # dataset_name = kwargs['X']
    # properties = context.dataset_tracker.get_properties_of(dataset_name)
    # dimensions = properties[PropertyKey.Dimensionality]

    # is_square = dimensions[0] == dimensions[1]
    # return is_square
