"""Rules for sklearn.linear_model.LogisticRegression."""

from astroid import nodes

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import (
    more_than_one_label,
    no_class_imbalance,
    no_high_pairwise_spearman_correlation,
    no_missing_data,
    no_multiclass_support,
    no_unequal_scales,
    require_consistent_sample_size,
    require_shape,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import (
    has_expected_parameters,
    no_constructor_hyperparameter_incompatibility,
)

_CONSTRUCTOR = "sklearn.linear_model.LogisticRegression"
_FIT = f"{_CONSTRUCTOR}.fit"


@rule(rule_id="LR-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_solver(context: RuleEvaluationContext) -> bool:
    """solver must be supported by LogisticRegression."""
    return no_constructor_hyperparameter_incompatibility(
        context,
        {"solver": ["lbfgs", "liblinear", "newton-cg", "newton-cholesky", "sag", "saga"]},
    )


@rule(rule_id="LR-0002", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_penalty(context: RuleEvaluationContext) -> bool:
    """penalty must be None, l1, l2, or elasticnet."""
    return no_constructor_hyperparameter_incompatibility(context, {"penalty": [None, "l2", "l1", "elasticnet"]})


@rule(rule_id="LR-0003", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def l1_requires_supported_solver(context: RuleEvaluationContext) -> bool:
    """penalty='l1' requires liblinear or saga."""
    return no_constructor_hyperparameter_incompatibility(context, {"solver": ["liblinear", "saga"]}, {"penalty": "l1"})


@rule(rule_id="LR-0004", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def elasticnet_requires_saga(context: RuleEvaluationContext) -> bool:
    """penalty='elasticnet' requires solver='saga'."""
    return no_constructor_hyperparameter_incompatibility(context, {"solver": "saga"}, {"penalty": "elasticnet"})


@rule(rule_id="LR-0005", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def no_penalty_requires_supported_solver(context: RuleEvaluationContext) -> bool:
    """penalty=None supports lbfgs, newton-cg, sag, and saga."""
    return no_constructor_hyperparameter_incompatibility(
        context,
        {"solver": ["newton-cg", "lbfgs", "sag", "saga"]},
        {"penalty": None},
    )


@rule(rule_id="LR-0006", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def multinomial_requires_supported_solver(context: RuleEvaluationContext) -> bool:
    """Multinomial classification requires a compatible solver."""
    return no_constructor_hyperparameter_incompatibility(
        context,
        {"solver": ["lbfgs", "newton-cg", "sag", "saga"]},
        {"multi_class": "multinomial"},
    )


@rule(rule_id="LR-0007", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def dual_requires_l2_liblinear(context: RuleEvaluationContext) -> bool:
    """dual=True requires penalty='l2' and solver='liblinear'."""
    return no_constructor_hyperparameter_incompatibility(
        context,
        {"penalty": "l2", "solver": "liblinear"},
        {"dual": True},
    )


@rule(rule_id="LR-0101", api_endpoint=_FIT, tags=["deprecated", "data"])
def solver_supports_binary_only(context: RuleEvaluationContext) -> bool:
    """liblinear and newton-cholesky do not support multiclass targets."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve LogisticRegression constructor")
    is_binary_only_solver = has_expected_parameters(constructor, context, {"solver": ["liblinear", "newton-cholesky"]})
    return not is_binary_only_solver or no_multiclass_support(context, "y")


@rule(rule_id="LR-0102", api_endpoint=_FIT, tags=["deprecated", "data"])
def target_has_multiple_classes(context: RuleEvaluationContext) -> bool:
    """Classification requires at least two target classes."""
    return more_than_one_label(context, "y")


@rule(rule_id="LR-0103", api_endpoint=_FIT, tags=["deprecated", "data"])
def target_is_one_dimensional(context: RuleEvaluationContext) -> bool:
    """The target vector must be one-dimensional."""
    return require_shape(context, "y", 1)


@rule(rule_id="LR-0104", api_endpoint=_FIT, tags=["deprecated", "data"])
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


@rule(rule_id="LR-0105", api_endpoint=_FIT, tags=["deprecated", "data"])
def comparable_feature_scales(context: RuleEvaluationContext) -> bool:
    """Sensitive solvers benefit from features on comparable scales."""
    return no_unequal_scales(data_parameter="X", context=context, threshold=10)


@rule(rule_id="LR-0106", api_endpoint=_FIT, tags=["deprecated", "data"])
def no_missing_feature_values(context: RuleEvaluationContext) -> bool:
    """Input features must not contain missing values."""
    return no_missing_data(data_parameter="X", context=context)


@rule(rule_id="LR-0107", api_endpoint=_FIT, tags=["deprecated", "data"])
def no_missing_target_values(context: RuleEvaluationContext) -> bool:
    """Target labels must not contain missing values."""
    return no_missing_data(data_parameter="y", context=context)


@rule(rule_id="LR-0108", api_endpoint=_FIT, tags=["deprecated", "data"])
def consistent_sample_size(context: RuleEvaluationContext) -> bool:
    """The feature matrix and target vector must have the same sample count."""
    return require_consistent_sample_size(context, "X", "y")


@rule(rule_id="LR-0109", api_endpoint=_FIT, tags=["deprecated", "data"])
def features_are_two_dimensional(context: RuleEvaluationContext) -> bool:
    """The feature matrix must be two-dimensional."""
    return require_shape(context, "X", 2)


@rule(rule_id="LR-0110", api_endpoint=_FIT, tags=["deprecated", "data"])
def features_have_low_correlation(context: RuleEvaluationContext) -> bool:
    """Highly correlated features can cause convergence and multicollinearity issues."""
    return no_high_pairwise_spearman_correlation(data_parameter="X", context=context, max_correlation_threshold=0.7)
