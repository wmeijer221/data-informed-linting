"""Rules for sklearn.naive_bayes.GaussianNB."""

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.column_order import preserve_column_order
from dille.rules.evaluators.data_.data import (
    column_property_greater_than,
    column_property_less_than,
    input_must_be_matrix,
    is_normally_distributed,
    is_numeric_data,
    max_iqr,
    mean_and_variance_are_similar,
    more_than_one_label,
    no_class_imbalance,
    no_high_pairwise_spearman_correlation,
    no_missing_data,
    no_unseen_classes,
    require_consistent_sample_size,
)

_CONSTRUCTOR = "sklearn.naive_bayes.GaussianNB"
_FIT = f"{_CONSTRUCTOR}.fit"
_PARTIAL_FIT = f"{_CONSTRUCTOR}.partial_fit"
_FIT_METHODS = [_FIT, _PARTIAL_FIT, f"{_CONSTRUCTOR}.fit_transform"]


@multi_rule(
    rule_id="GNB-0101",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def no_missing_target_values(context: RuleEvaluationContext) -> bool:
    """Target labels must not contain missing values."""
    return no_missing_data(data_parameter="y", context=context)


@multi_rule(
    rule_id="GNB-0102",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def target_has_multiple_classes(context: RuleEvaluationContext) -> bool:
    """Classification requires at least two distinct target classes."""
    return more_than_one_label(context, "y")


@multi_rule(
    rule_id="GNB-0103",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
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


@multi_rule(
    rule_id="GNB-0104",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_are_two_dimensional(context: RuleEvaluationContext) -> bool:
    """The feature matrix must be two-dimensional."""
    return input_must_be_matrix(context, "X")


@multi_rule(
    rule_id="GNB-0105",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def no_missing_feature_values(context: RuleEvaluationContext) -> bool:
    """Feature values must not be missing."""
    return no_missing_data(data_parameter="X", context=context)


@multi_rule(
    rule_id="GNB-0106",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def consistent_sample_size(context: RuleEvaluationContext) -> bool:
    """The feature matrix and target vector must have the same sample count."""
    return require_consistent_sample_size(context, "X", "y")


@multi_rule(
    rule_id="GNB-0107",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_have_nontrivial_variance(context: RuleEvaluationContext) -> bool:
    """Near-constant features can destabilize Gaussian likelihood estimates."""
    return column_property_greater_than(data_parameter="X", context=context, property_name="variance", threshold=1e-8)


@multi_rule(
    rule_id="GNB-0108",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_have_low_skew(context: RuleEvaluationContext) -> bool:
    """Strongly skewed features violate the Gaussian distribution assumption."""
    return column_property_less_than(data_parameter="X", context=context, property_name="skew", threshold=2)


@multi_rule(
    rule_id="GNB-0109",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_are_numeric(context: RuleEvaluationContext) -> bool:
    """GaussianNB requires numeric features."""
    return is_numeric_data(data_parameter="X", context=context)


@multi_rule(
    rule_id="GNB-0110",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_approximately_normal(context: RuleEvaluationContext) -> bool:
    """Features should approximately follow Gaussian distributions."""
    return is_normally_distributed(data_parameter="X", context=context, max_p_value=0.05)


@multi_rule(
    rule_id="GNB-0111",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def limit_feature_z_scores(context: RuleEvaluationContext) -> bool:
    """Extreme feature outliers can violate the Gaussian assumption."""
    return column_property_less_than(data_parameter="X", context=context, property_name="max_z_score", threshold=3)


@multi_rule(
    rule_id="GNB-0112",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def limit_feature_iqr_outliers(context: RuleEvaluationContext) -> bool:
    """Features should not contain extreme IQR outliers."""
    return max_iqr(data_parameter="X", context=context, iqr_ratio=1.5)


@multi_rule(
    rule_id="GNB-0113",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_have_low_kurtosis(context: RuleEvaluationContext) -> bool:
    """Strongly heavy-tailed features violate the Gaussian assumption."""
    return column_property_less_than(data_parameter="X", context=context, property_name="kurtosis", threshold=5)


@multi_rule(
    rule_id="GNB-0114",
    api=_CONSTRUCTOR,
    endpoints=["fit", "partial_fit"],
    tags=["deprecated", "data"],
)
def features_have_low_correlation(context: RuleEvaluationContext) -> bool:
    """Highly correlated features undermine the naive conditional-independence assumption."""
    return no_high_pairwise_spearman_correlation(data_parameter="X", context=context, max_correlation_threshold=0.7)


@multi_rule(
    rule_id="GNB-0201",
    api=_CONSTRUCTOR,
    endpoints=["predict", "score"],
    tags=["deprecated", "structural"],
)
def preserve_fitted_feature_order(context: RuleEvaluationContext) -> bool:
    """Prediction features must use the same column order as training data."""
    return preserve_column_order(context, target="X", other_methods=_FIT_METHODS, other_target="X")


@multi_rule(
    rule_id="GNB-0202",
    api=_CONSTRUCTOR,
    endpoints=["predict", "score"],
    tags=["deprecated", "data"],
)
def limit_prediction_z_scores(context: RuleEvaluationContext) -> bool:
    """Extreme prediction-time outliers can destabilize Gaussian likelihoods."""
    return column_property_less_than(data_parameter="X", context=context, property_name="max_z_score", threshold=4)


@multi_rule(
    rule_id="GNB-0203",
    api=_CONSTRUCTOR,
    endpoints=["predict", "score"],
    tags=["deprecated", "structural", "data"],
)
def fitted_and_prediction_distributions_are_similar(context: RuleEvaluationContext) -> bool:
    """Prediction data should remain statistically similar to the fitted data."""
    return mean_and_variance_are_similar(context, target="X", other_methods=_FIT_METHODS, other_target="X", min_p_value=0.05)


@multi_rule(
    rule_id="GNB-0204",
    api=_CONSTRUCTOR,
    endpoints=["predict", "score"],
    tags=["deprecated", "data"],
)
def prediction_features_have_nontrivial_variance(context: RuleEvaluationContext) -> bool:
    """Near-constant prediction features carry little discriminative information."""
    return column_property_greater_than(data_parameter="X", context=context, property_name="variance", threshold=1e-8)


@rule(rule_id="GNB-0205", api_endpoint=f"{_CONSTRUCTOR}.score", tags=["deprecated", "data", "structural"])
def no_unseen_prediction_classes(context: RuleEvaluationContext) -> bool:
    """Scoring labels must come from the classes observed during fitting."""
    return no_unseen_classes(context, target="y", other_methods=_FIT_METHODS, other_target="y")
