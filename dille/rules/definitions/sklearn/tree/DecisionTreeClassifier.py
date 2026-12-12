"""Rules for sklearn.tree.DecisionTreeClassifier."""

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.column_order import preserve_column_order
from dille.rules.evaluators.data_.data import (
    column_property_greater_than,
    more_than_one_label,
    no_class_imbalance,
    no_high_cardinality,
    no_missing_data,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import (
    has_expected_parameters,
    hyperparameter_must_be_greater_than,
    hyperparameter_must_be_less_than,
    parameter_must_be_specified,
)

_CONSTRUCTOR = "sklearn.tree.DecisionTreeClassifier"
_FIT = f"{_CONSTRUCTOR}.fit"


@rule(rule_id="DTC-0001", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def require_max_depth(context: RuleEvaluationContext) -> bool:
    """An explicit max_depth constraint is recommended to reduce overfitting."""
    return parameter_must_be_specified(context, "max_depth")


@rule(rule_id="DTC-0002", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def require_min_samples_leaf(context: RuleEvaluationContext) -> bool:
    """An explicit min_samples_leaf constraint is recommended to reduce overfitting."""
    return parameter_must_be_specified(context, "min_samples_leaf")


@rule(rule_id="DTC-0003", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def max_depth_at_most_30(context: RuleEvaluationContext) -> bool:
    """max_depth values above 30 can overfit small and medium datasets."""
    return hyperparameter_must_be_less_than(context, "max_depth", 30)


@rule(rule_id="DTC-0004", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def min_samples_leaf_at_most_5(context: RuleEvaluationContext) -> bool:
    """Leaves with fewer than five samples have unreliable probability estimates."""
    return hyperparameter_must_be_less_than(context, "min_samples_leaf", 5)


@rule(rule_id="DTC-0005", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def min_samples_split_at_least_2(context: RuleEvaluationContext) -> bool:
    """min_samples_split must be at least two to permit a split."""
    return hyperparameter_must_be_greater_than(context, "min_samples_split", 1)


@rule(rule_id="DTC-0006", api_endpoint=_CONSTRUCTOR, tags=["deprecated", "hyperparameter"])
def valid_criterion(context: RuleEvaluationContext) -> bool:
    """criterion must be one of gini, entropy, or log_loss."""
    return has_expected_parameters(context.call_node, context, {"criterion": ["gini", "entropy", "log_loss"]})


@rule(rule_id="DTC-0101", api_endpoint=_FIT, tags=["deprecated", "data"])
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


@rule(rule_id="DTC-0102", api_endpoint=_FIT, tags=["deprecated", "data"])
def no_missing_target_data(context: RuleEvaluationContext) -> bool:
    """Target labels must not contain missing values."""
    return no_missing_data(data_parameter="y", context=context)


@rule(rule_id="DTC-0103", api_endpoint=_FIT, tags=["deprecated", "data"])
def target_has_multiple_classes(context: RuleEvaluationContext) -> bool:
    """Classification requires at least two distinct target classes."""
    return more_than_one_label(context, "y")


@rule(rule_id="DTC-0104", api_endpoint=_FIT, tags=["deprecated", "data"])
def no_missing_feature_data(context: RuleEvaluationContext) -> bool:
    """Missing feature values are incompatible with monotonic constraints."""
    return no_missing_data(data_parameter="X", context=context)


@rule(rule_id="DTC-0105", api_endpoint=_FIT, tags=["deprecated", "data"])
def limit_feature_cardinality(context: RuleEvaluationContext) -> bool:
    """High-cardinality features can make tree fitting less efficient."""
    return no_high_cardinality(data_parameter="X", context=context, max_cardinality=10)


@rule(rule_id="DTC-0106", api_endpoint=_FIT, tags=["deprecated", "data"])
def require_feature_variance(context: RuleEvaluationContext) -> bool:
    """Constant features provide no useful split information."""
    return column_property_greater_than(data_parameter="X", context=context, property_name="variance", threshold=1e-8)


@multi_rule(
    rule_id="DTC-0201",
    api=_CONSTRUCTOR,
    endpoints=["predict", "score", "predict_log_proba", "predict_proba"],
    tags=["deprecated", "structural"],
)
def preserve_fitted_feature_order(context: RuleEvaluationContext) -> bool:
    """Prediction columns must match the feature order seen during fitting."""
    return preserve_column_order(
        context,
        target="X",
        other_methods=_FIT,
        other_target="X",
    )
