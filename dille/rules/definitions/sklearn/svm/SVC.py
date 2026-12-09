"""Rules for sklearn.svm.SVC."""

from dataclasses import replace

from astroid import nodes

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import (
    no_class_imbalance,
    no_high_cardinality,
    no_multiclass_support,
    no_unequal_ranges,
    no_unequal_scales,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import (
    has_expected_parameters,
    no_constructor_hyperparameter_incompatibility,
)

_CONSTRUCTOR = "sklearn.svm.SVC"
_FIT = f"{_CONSTRUCTOR}.fit"
_PREDICTION_METHODS = ["predict", "predict_log_proba", "predict_proba", "score"]


def _constructor_kwargs(context: RuleEvaluationContext):
    return context.state.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)


@rule(rule_id="SVC-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_gamma(context: RuleEvaluationContext) -> bool:
    """gamma must be 'scale' or 'auto'."""
    return no_constructor_hyperparameter_incompatibility(context, {"gamma": ["scale", "auto"]})


@rule(rule_id="SVC-0002", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_kernel(context: RuleEvaluationContext) -> bool:
    """kernel must be a supported SVC kernel."""
    return no_constructor_hyperparameter_incompatibility(
        context, {"kernel": ["linear", "poly", "rbf", "sigmoid", "precomputed"]}
    )


@rule(rule_id="SVC-0003", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_decision_function_shape(context: RuleEvaluationContext) -> bool:
    """decision_function_shape must be 'ovo' or 'ovr'."""
    return no_constructor_hyperparameter_incompatibility(context, {"decision_function_shape": ["ovo", "ovr"]})


@rule(rule_id="SVC-0101", api_endpoint=_FIT, tags=["deprecated", "data"])
def balanced_target(context: RuleEvaluationContext) -> bool:
    """Target classes should be balanced or accounted for with sample weights."""
    return no_class_imbalance(
        context,
        data_parameter="y",
        max_p_value=0.05,
        # Fernández et al. (2008, Section 5) call an imbalance ratio (the size of the largest class divided by that of the
        # smallest class) between 1.5 and 3 a low imbalance, and the KEEL imbalanced data repository follows them. (see
        # A. Fernández et al. 2008. A study of the behaviour of linguistic fuzzy rule based classification systems in the
        # framework of imbalanced data-sets. Fuzzy Sets and Systems 159(18).)
        max_imbalance=1.5,
    )


@rule(rule_id="SVC-0102", api_endpoint=_FIT, tags=["deprecated", "data"])
def precomputed_kernel_requires_square_matrix(context: RuleEvaluationContext) -> bool:
    """A precomputed kernel requires a square sample-by-sample matrix."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve SVC constructor")
    if not has_expected_parameters(constructor, context, {"kernel": ["precomputed"]}):
        return True
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get_node(keyword="X")
    if not isinstance(source, nodes.NodeNG):
        raise TypeError("X must be an astroid node")
    shape = context.state.property_resolver.get_property(node=source, property="shape")
    return len(shape) == 2 and shape[0] == shape[1]


@rule(rule_id="SVC-0103", api_endpoint=_FIT, tags=["deprecated", "data"])
def features_have_comparable_scales(context: RuleEvaluationContext) -> bool:
    """SVC performance is sensitive to feature scale differences."""
    return no_unequal_scales(data_parameter="X", context=context, threshold=10)


@rule(rule_id="SVC-0104", api_endpoint=_FIT, tags=["deprecated", "data"])
def features_have_comparable_ranges(context: RuleEvaluationContext) -> bool:
    """Feature ranges should be comparable for distance-based kernels."""
    return no_unequal_ranges(data_parameter="X", context=context)


@rule(rule_id="SVC-0105", api_endpoint=_FIT, tags=["deprecated", "data"])
def limit_feature_cardinality(context: RuleEvaluationContext) -> bool:
    """High-cardinality input features can increase kernel computation cost."""
    return no_high_cardinality(data_parameter="X", context=context, max_cardinality=30)


@rule(rule_id="SVC-0106", api_endpoint=_FIT, tags=["deprecated", "hyperparameter"])
def cache_fits_kernel_memory_estimate(context: RuleEvaluationContext) -> bool:
    """The SVC cache should cover the approximate kernel matrix size."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise TypeError("Could not resolve SVC constructor")
    if not has_expected_parameters(constructor, context, {"kernel": ["rbf", "poly", "sigmoid"]}):
        return True
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get_node(keyword="X")
    if not isinstance(source, nodes.NodeNG):
        raise TypeError("X must be an astroid node")
    columns = context.state.property_resolver.get_property(node=source, property="columns", prop_type=list[str])
    feature_count = len(columns)
    approx_memory_mb = (feature_count**2 * 8) / (1024**2)
    cache_size = _constructor_kwargs(context).get_const(keyword="cache_size")
    return isinstance(cache_size, int | float) and approx_memory_mb <= cache_size


@multi_rule(
    rule_id="SVC-0201",
    api=_CONSTRUCTOR,
    endpoints=_PREDICTION_METHODS,
    tags=["deprecated", "data", "hyperparameter"],
)
def ovr_tie_breaking_requires_binary_classes(context: RuleEvaluationContext) -> bool:
    """OVR tie-breaking is only useful and supported for multiclass prediction."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve SVC constructor")
    constructor_kwargs = context.state.node_kwarg_resolver.get(constructor)
    if (
        not constructor_kwargs.get_const(keyword="break_ties")
        or constructor_kwargs.get_const(keyword="decision_function_shape") != "ovr"
    ):
        return True

    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, _FIT)
    fit_context = replace(context, call_node=fit_call)
    return no_multiclass_support(fit_context, "y")
