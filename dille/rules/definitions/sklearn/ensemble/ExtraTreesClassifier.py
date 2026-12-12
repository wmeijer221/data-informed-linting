"""Rules for sklearn.ensemble.ExtraTreesClassifier."""

from astroid import nodes

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import (
    column_property_greater_than,
    more_than_one_label,
    no_class_imbalance,
    no_missing_data,
    no_multi_output_support,
    no_multiclass_support,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import (
    has_expected_parameters,
    no_constructor_hyperparameter_incompatibility,
)

_CONSTRUCTOR = "sklearn.ensemble.ExtraTreesClassifier"
_FIT = f"{_CONSTRUCTOR}.fit"


def _constructor_value(context: RuleEvaluationContext, parameter: str):
    kwargs = context.state.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    return kwargs.get_const(keyword=parameter)


@rule(rule_id="ETC-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_constructor_hyperparameters(context: RuleEvaluationContext) -> bool:
    """Criterion, max_features, and class_weight must use supported values."""
    return no_constructor_hyperparameter_incompatibility(
        context,
        {
            "criterion": ["gini", "entropy", "log_loss"],
            "max_features": ["sqrt", "log2", None],
            "class_weight": ["balanced", "balanced_subsample"],
        },
    )


@rule(rule_id="ETC-0002", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def max_samples_requires_bootstrap(context: RuleEvaluationContext) -> bool:
    """Setting max_samples requires bootstrap=True."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve ExtraTreesClassifier constructor")
    if _constructor_value(context, "max_samples") is None:
        return True
    return has_expected_parameters(constructor, context, {"bootstrap": [True]})


@rule(rule_id="ETC-0003", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def balanced_subsample_requires_bootstrap(context: RuleEvaluationContext) -> bool:
    """class_weight='balanced_subsample' requires bootstrap=True."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not resolve ExtraTreesClassifier constructor")
    if _constructor_value(context, "class_weight") != "balanced_subsample":
        return True
    return has_expected_parameters(constructor, context, {"bootstrap": [True]})


@rule(rule_id="ETC-0101", api_endpoint=_FIT, tags=["deprecated", "data"])
def monotonic_constraints_require_binary_targets(context: RuleEvaluationContext) -> bool:
    """Monotonic constraints support binary targets only."""
    if _constructor_value(context, "monotonic_cst") is None:
        return True
    return no_multiclass_support(context, "y")


@rule(rule_id="ETC-0102", api_endpoint=_FIT, tags=["deprecated", "data"])
def monotonic_constraints_require_single_output(context: RuleEvaluationContext) -> bool:
    """Monotonic constraints do not support multi-output classification."""
    if _constructor_value(context, "monotonic_cst") is None:
        return True
    return no_multi_output_support(context, "y")


@rule(rule_id="ETC-0103", api_endpoint=_FIT, tags=["deprecated", "data"])
def target_has_multiple_classes(context: RuleEvaluationContext) -> bool:
    """Classification requires at least two distinct target classes."""
    return more_than_one_label(context, "y")


@rule(rule_id="ETC-0104", api_endpoint=_FIT, tags=["deprecated", "data"])
def balanced_target(context: RuleEvaluationContext) -> bool:
    """Target classes should be balanced unless balanced_subsample is configured."""
    if _constructor_value(context, "class_weight") == "balanced_subsample":
        return True
    balanced_enough = no_class_imbalance(
        context,
        data_parameter="y",
        max_p_value=0.05,
        # Fernández et al. (2008, Section 5) call an imbalance ratio (the size of the largest class divided by that of the
        # smallest class) between 1.5 and 3 a low imbalance, and the KEEL imbalanced data repository follows them. (see
        # A. Fernández et al. 2008. A study of the behaviour of linguistic fuzzy rule based classification systems in the
        # framework of imbalanced data-sets. Fuzzy Sets and Systems 159(18).)
        max_imbalance=1.5,
    )
    return balanced_enough


@rule(rule_id="ETC-0105", api_endpoint=_FIT, tags=["deprecated", "data"])
def monotonic_constraints_require_complete_data(context: RuleEvaluationContext) -> bool:
    """Monotonic constraints do not support missing feature values."""
    if _constructor_value(context, "monotonic_cst") is None:
        return True
    return no_missing_data(data_parameter="X", context=context)


@rule(rule_id="ETC-0106", api_endpoint=_FIT, tags=["deprecated", "data", "hyperparameter"])
def enough_trees_for_high_dimensional_data(context: RuleEvaluationContext) -> bool:
    """Datasets with more than 100 features should use more than 100 trees."""
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get_node(keyword="X")
    if not isinstance(source, nodes.NodeNG):
        raise TypeError("X must be an astroid node")
    columns = context.state.property_resolver.get_property(node=source, property="column_count", with_any_column=True)
    n_estimators = _constructor_value(context, "n_estimators")
    return columns <= 100 or n_estimators > 100


@rule(rule_id="ETC-0107", api_endpoint=_FIT, tags=["deprecated", "data", "hyperparameter"])
def constrain_trees_for_large_datasets(context: RuleEvaluationContext) -> bool:
    """Large datasets should use min_samples_split greater than two."""
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get_node(keyword="X")
    if not isinstance(source, nodes.NodeNG):
        raise TypeError("X must be an astroid node")
    row_count = context.state.property_resolver.get_property(node=source, property="row_count", with_any_column=True)
    if row_count <= 10_000:
        return True
    min_samples_split = _constructor_value(context, "min_samples_split")
    return isinstance(min_samples_split, int) and min_samples_split > 2


@rule(rule_id="ETC-0108", api_endpoint=_FIT, tags=["deprecated", "data"])
def features_have_nontrivial_variance(context: RuleEvaluationContext) -> bool:
    """Features with near-zero variance provide little split information."""
    return column_property_greater_than(data_parameter="X", context=context, property_name="variance", threshold=1e-8)
