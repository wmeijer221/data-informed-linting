"""
This module implements the rule suite for sklearn's RandomForestClassifier.
The evaluation logic for rules that are RFC-specific are implemented here directly,
otherwise, they simply defer evaluation to modules that implement common logic (e.g.,
checking class imbalance).
"""

import logging
from typing import Callable

import numpy
from astroid import nodes

from dille.rules.decorators import multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.data_.data import (
    no_class_imbalance,
    no_high_pairwise_spearman_correlation,
    no_high_uniqueness,
    no_missing_data,
    no_unequal_cardinalities_by_entropy,
)
from dille.rules.evaluators.hyperparameters.hyperparameters import (
    SetToAnything,
    has_expected_parameters,
    hyperparameter_must_be_between,
    hyperparameter_must_be_greater_than,
    hyperparameter_must_be_less_than,
    is_constant,
)
from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS as _ALL_EVALUATION_METRIC_FUNCTIONS
from dille.rules.evaluators.structural.cross_validation import use_cross_validation as estimator_uses_cross_validation
from dille.rules.evaluators.structural.equivalent_preprocessing import no_unequal_data_preprocessing_between_pipelines
from dille.rules.evaluators.structural.evaluation_metrics import (
    SKLEARN_CLASSIFICATION_METRIC_CONFIG,
    no_invalid_evaluation_metrics,
)
from dille.rules.evaluators.structural.non_overlapping_data import use_random_train_and_test_data
from dille.rules.evaluators.structural.scoring_metrics import SKLEARN_CLASSIFICATION_SCORING_CONFIG, no_invalid_scoring_metric
from dille.rules.evaluators.structural.use_validation_data import uses_distinct_validation_data
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)


# ── Constructor rules ────────────────────────────────────────────────────────────

_CONSTR_ENDPOINT = "sklearn.ensemble.RandomForestClassifier"
_PREDICTOR_CONSTRUCTORS = {_CONSTR_ENDPOINT}


@rule(rule_id="RFC-0001", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_n_estimators_hyperparameter(context: RuleEvaluationContext) -> bool:
    return hyperparameter_must_be_greater_than(context, parameter="n_estimators", threshold=0, inclusive=False)


@rule(rule_id="RFC-0002", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_criterion_hyperparameter(context: RuleEvaluationContext) -> bool:
    expected = {"criterion": ["gini", "entropy", "log_loss"]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    return is_in_set


@rule(rule_id="RFC-0003", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_max_depth_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "max_depth"
    expected = {param: [None]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    if is_in_set:
        return is_in_set
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=0, inclusive=False)


@rule(rule_id="RFC-0004", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_min_samples_split_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "min_samples_split"
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    arg = kwargs.get_const(keyword=param)
    if isinstance(arg, float):
        return hyperparameter_must_be_between(context, param, bounds=(0.0, 1.0), inclusive=True)
    else:
        return hyperparameter_must_be_greater_than(context, param, threshold=0, inclusive=True)


@rule(rule_id="RFC-0005", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_min_weight_fraction_leaf_hyperparameter(context: RuleEvaluationContext) -> bool:
    return hyperparameter_must_be_between(context, parameter="min_weight_fraction_leaf", bounds=(0.0, 1.0), inclusive=True)


@rule(rule_id="RFC-0006", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_max_features_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "max_features"
    expected = {param: ["sqrt", "log2", None]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    if is_in_set:
        return is_in_set
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=0, inclusive=False)


@rule(rule_id="RFC-0007", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_max_leaf_nodes_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "max_leaf_nodes"
    expected = {param: [None]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    if is_in_set:
        return is_in_set
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=0, inclusive=False)


@rule(rule_id="RFC-0008", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_min_impurity_decrease_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "min_impurity_decrease"
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=0, inclusive=True)


@rule(rule_id="RFC-0009", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_n_jobs_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "n_jobs"
    expected = {param: [None]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    if is_in_set:
        return is_in_set
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=-1, inclusive=True)


@rule(rule_id="RFC-0010", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_class_weight_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "class_weight"
    expected = {param: ["balanced", "balanced_subsample", None]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    if is_in_set:
        return is_in_set
    return not is_constant(context, target_parameter=param)


@rule(rule_id="RFC-0011", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_ccp_alpha_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "ccp_alpha"
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=0, inclusive=True)


@rule(rule_id="RFC-0012", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_max_samples_hyperparameter(context: RuleEvaluationContext) -> bool:
    param = "max_samples"
    expected = {param: [None]}
    is_in_set = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    if is_in_set:
        return is_in_set
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    arg = kwargs.get_const(keyword=param)
    if isinstance(arg, float):
        return hyperparameter_must_be_between(context, param, bounds=(0.0, 1.0), inclusive=True)
    return hyperparameter_must_be_greater_than(context, parameter=param, threshold=0, inclusive=True)


@rule(rule_id="RFC-0013", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_random_state_hyperparameter(context: RuleEvaluationContext) -> bool:
    expected: dict = {"random_state": SetToAnything}
    uses_random_state = has_expected_parameters(context.call_node, context, expected_parameters=expected)
    return uses_random_state


@rule(rule_id="RFC-0015", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_max_samples_without_bootstrap(context: RuleEvaluationContext) -> bool:
    """
    The max_samples hyperparameter can only be set when bootstrap is true.
    """
    expected_bootstrap = {"bootstrap": [False], "max_samples": SetToAnything}
    max_samples_without_bootstrap = has_expected_parameters(context.call_node, context, expected_parameters=expected_bootstrap)
    return not max_samples_without_bootstrap


@rule(rule_id="RFC-0016", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter"])
def invalid_oob_score_without_bootstrap(context: RuleEvaluationContext) -> bool:
    """
    The oob_score hyperparameter can only be set to true when bootstrap is true.
    """
    expected_bootstrap = {"bootstrap": [False], "oob_score": [True]}
    oob_score_without_bootstrap = has_expected_parameters(context.call_node, context, expected_parameters=expected_bootstrap)
    return not oob_score_without_bootstrap


@rule(rule_id="RFC-0017", api_endpoint=_CONSTR_ENDPOINT, tags=["hyperparameter", "tosem-h2", "tosem"])
def no_huge_forest(context: RuleEvaluationContext) -> bool:
    """
    The total number of trained subtrees should not be high as more
    trees yield diminishing returns, converging asymptotically. Most
    information is learned in the first 100 trees, with very limited
    information gain after, e.g., 1000. (see P. Probst. 2019. Hyperparameters
    and turning strategies for random forest.)
    """
    return hyperparameter_must_be_less_than(context, parameter="n_estimators", threshold=1000, inclusive=False)


# ── Fit rules ────────────────────────────────────────────────────────────

_FIT_ENDPOINT = f"{_CONSTR_ENDPOINT}.fit"
_PREDICTOR_PARAMETER = "X"
_LABEL_PARAMETER = "y"


@rule(rule_id="RFC-0101", api_endpoint=_FIT_ENDPOINT, tags=["data", "tosem-d7", "tosem"])
def no_high_unique_features(context: RuleEvaluationContext) -> bool:
    """
    If the number of unique elements in the labels is
    larger than 50%, this can cause very high memory usage.
    (see scikit-learn (#16399, #26335))
    )
    """
    # TODO: These thresholds mirror the warning scikit-learn raises in `type_of_target` (#16399, #26335): more
    # than 20 samples and more than 50% unique classes. The ratio does not scale well with the number of
    # rows, however. The memory of a tree's `value` array is roughly nodes * classes * 8 bytes, and fully
    # grown trees have about as many nodes as rows, so at a fixed ratio memory grows quadratically with
    # the row count. 50% uniqueness on a few dozen rows is harmless but gets flagged, while 1% uniqueness on
    # 100K rows (about 1 GB per tree) is harmful but passes.
    low_enough = no_high_uniqueness(
        context, data_parameter=_LABEL_PARAMETER, minimum_rows_threshold=20, uniqueness_threshold=0.5
    )
    return low_enough


@rule(rule_id="RFC-0109", api_endpoint=_FIT_ENDPOINT, tags=["data", "tosem-d6", "tosem"])
def no_unequal_feature_cardinalities(context: RuleEvaluationContext) -> bool:
    """
    The feature importance metric is known to be biased towards features with a high cardinality.
    (see P. Probst. 2019. Hyperparameters and turning strategies for random forest.)
    """

    # A feature with more candidate split points (distinct values - 1) is more likely to be selected by chance, as in a
    # multiple testing situation. (see C. Strobl et al. 2007. Bias in random forest variable importance measures:
    # Illustrations, sources and a solution.) No single measure of unequal cardinalities exists. We measure how evenly
    # the split points are spread across the features with Pielou's evenness index: the Shannon entropy of the features'
    # shares of all split points, divided by its maximum. It is 1 when all features have as many split points, and
    # approaches 0 when one feature has nearly all of them. (see E. C. Pielou. 1966. The measurement of diversity in
    # different types of biological collections. Journal of Theoretical Biology 13. doi:10.1016/0022-5193(66)90013-0)
    low_enough = no_unequal_cardinalities_by_entropy(
        context=context,
        data_parameter=_PREDICTOR_PARAMETER,
        # No established threshold for the evenness exists, so 0.7 is our own choice. For example, when one feature has a
        # share s of all split points and the other features share the rest evenly, a fault is reported once s exceeds
        # about 0.81 (2 features), 0.58 (10 features), or 0.45 (100 features).
        equality_threshold=0.7,
    )

    # low_enough = no_unequal_cardinalities_by_random_chance(
    #     context=context,
    #     data_parameter=PREDICTOR_PARAMETER,
    #     # 50% as this means it becomes more likely to pick an irrelevant but high-cardinality feature
    #     threshold_problematic_chance=0.5,
    #     # The probability (5%) that a uninformative decision point is picked over an informative one.
    #     p_random_split_beats_signal=0.05
    # )

    return low_enough


@rule(rule_id="RFC-0102", api_endpoint=_FIT_ENDPOINT, tags=["data", "tosem-d1", "tosem"])
def no_class_imbalance_on_fit(context: RuleEvaluationContext) -> bool:
    """
    'The predicted variable must have balanced classes as
    class imbalance has a negative impact on prediction performance
    on the minority class. Class imbalance can be managed by assigning
    weights to the data points or by resampling. (see Weiss et al.
    2010. Mining with Rare Cases, Cieslak et al. 2008. Learning Decision
    Trees for Unbalanced Data, and Chen et al. 2004. Using random
    forest to learn imbalanced data.)'
    """
    balanced_enough = no_class_imbalance(
        context,
        data_parameter=_LABEL_PARAMETER,
        max_p_value=0.05,
        # Fernández et al. (2008, Section 5) call an imbalance ratio (the size of the largest class divided by that of the
        # smallest class) between 1.5 and 3 a low imbalance, and the KEEL imbalanced data repository follows them. (see
        # A. Fernández et al. 2008. A study of the behaviour of linguistic fuzzy rule based classification systems in the
        # framework of imbalanced data-sets. Fuzzy Sets and Systems 159(18).)
        max_imbalance=1.5,
    )
    return balanced_enough


@rule(rule_id="RFC-0103", api_endpoint=_FIT_ENDPOINT, tags=["data", "hyperparameter"])
def no_large_max_features(context: RuleEvaluationContext) -> bool:
    """
    'The number of features that are randomly sampled should not be high
    in comparison to the total number of features in the dataset used to
    train the model, as this causes correlation between subtrees.
    (see T. Breiman. 2001. Random Forests)'
    """
    # Test the prerequisite that bootstrap is enabled.
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if constructor is None or not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not find constructor.")
    expected_bootstrap = {"bootstrap": [True]}
    uses_bootstrap = has_expected_parameters(constructor, context, expected_parameters=expected_bootstrap)
    if not uses_bootstrap:
        return True

    # Rule parameters
    minimum_number_of_features = 4
    max_fraction_of_features = 0.5
    wide_data_threshold = 500

    # Evaluate the rule
    hyperparams = context.state.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    max_features = hyperparams.get_const(keyword="max_features")
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    input_data = kwargs.get(keyword=_PREDICTOR_PARAMETER)
    if not isinstance(input_data, nodes.NodeNG):
        raise TypeError("input_data must be astroid.nodes.NodeNG")
    column_count = context.state.property_resolver.get_property(node=input_data, property="column_count")
    max_features = __map_max_features_to_number(max_features, column_count)
    if max_features <= minimum_number_of_features:
        # This range captures where sqrt(max_features) >= 0.5 * max_features.
        # I don't have real evidence why we should do this, but it solves a lot of false flags
        # with narrow data frames and default hyperparameters.
        return True
    reasonably_small = max_features < max_fraction_of_features * column_count
    # If the data is wide, you risk losing information when you limit the number of random features,
    # meaning we don't have to test it. If the data is not wide, it should be reasonably small to
    # avoid correlation.
    no_wide_data = column_count < wide_data_threshold
    # TODO: This contradicts the comment above: wide data always fails, whatever `max_features` is (#91).
    return reasonably_small and no_wide_data


def __map_max_features_to_number(max_features: str | int | float | None, column_count: int) -> int:
    """Helper method to parse the max_features hyperparameter to a number."""
    MAPPING1: dict[str | None, Callable[..., float | int]] = {
        "sqrt": lambda x: numpy.sqrt(x),
        "log2": lambda x: numpy.log2(x),
        None: lambda _: column_count,
    }
    MAPPING2: dict[type, Callable[..., float | int]] = {int: lambda x: x, float: lambda x: x * column_count}
    if max_features in MAPPING1:
        f = MAPPING1[max_features]
        max_features = f(column_count)
    elif type(max_features) in MAPPING2:
        f = MAPPING2[type(max_features)]
        max_features = f(max_features)
    else:
        raise TypeError("Received unexpected max_features", max_features)
    max_features = int(numpy.ceil(max_features))
    return max_features


@rule(rule_id="RFC-0104", api_endpoint=_FIT_ENDPOINT, tags=["hyperparameter", "tosem-h1", "tosem"])
def no_large_max_samples(context: RuleEvaluationContext) -> bool:
    """
    'You should reduce the max_samples hyperparameter.
    The sample size for bootstraps should not be high in comparison
    with the total dataset size used to train the model. This causes
    correlation between subtrees, increasing your model\'s bias.
    (see P. Probst. 2019. Hyperparameters and turning strategies for random forest.)'
    """
    return _no_large_max_samples(context, compare_to_defaults=True, compare_to_row_count=False)


@rule(rule_id="RFC-0110", api_endpoint=_FIT_ENDPOINT, tags=["hyperparameter", "tosem-h1"])
def no_large_explicit_max_samples(context: RuleEvaluationContext) -> bool:
    """
    'You should reduce the max_samples hyperparameter you set.
    The sample size for bootstraps should not be high in comparison
    with the total dataset size used to train the model. This causes
    correlation between subtrees, increasing your model\'s bias.
    (see P. Probst. 2019. Hyperparameters and turning strategies for random forest.)'
    """
    return _no_large_max_samples(context, compare_to_defaults=False, compare_to_row_count=False)


@rule(rule_id="RFC-0111", api_endpoint=_FIT_ENDPOINT, tags=["data", "hyperparameter"])
def no_large_max_samples_for_data(context: RuleEvaluationContext) -> bool:
    """
    'You should reduce the max_samples hyperparameter.
    The sample size for bootstraps should not be high in comparison
    with the total dataset size used to train the model. This causes
    correlation between subtrees, increasing your model\'s bias.
    (see P. Probst. 2019. Hyperparameters and turning strategies for random forest.)'
    """
    return _no_large_max_samples(context, compare_to_defaults=True, compare_to_row_count=True)


def _no_large_max_samples(context: RuleEvaluationContext, *, compare_to_defaults: bool, compare_to_row_count: bool) -> bool:
    """
    Tests whether the bootstrap sample size (`max_samples`) is small compared to the training data (TOSEM H1).
    When `compare_to_defaults` is disabled, only an explicitly set `max_samples` is tested, so the API's default
    (`max_samples=None`, i.e., all rows) is not reported. The `bootstrap` prerequisite is always tested with its
    effective value, as the default (`bootstrap=True`) does enable bootstrapping.
    An absolute sample count (an integer `max_samples`) can only be tested against the row count of the training
    data. When `compare_to_row_count` is disabled, the data is not used, so only fractions (and the default) are tested.
    """
    # Test the prerequisite that bootstrap is enabled.
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if constructor is None or not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not find constructor.")
    expected_bootstrap = {"bootstrap": [True]}
    uses_bootstrap = has_expected_parameters(constructor, context, expected_parameters=expected_bootstrap)
    if not uses_bootstrap:
        return True

    # Rule parameters
    # The upper bound of the sample sizes that Probst et al. (2019, Section 3.5) tune with their tuneRanger package:
    # [0.2n, 0.9n], with n the number of rows (`makeNumericParam("sample.fraction", lower = 0.2, upper = 0.9)`).
    max_fraction_of_rows = 0.9

    # Evaluate the rule
    hyperparams = context.state.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    if not compare_to_defaults and hyperparams.is_default_kwarg(keyword="max_samples"):
        # The API's default is not tested, so a `max_samples` that isn't explicitly set satisfies the rule.
        return True
    max_samples = hyperparams.get_const(keyword="max_samples")
    if max_samples is None:
        max_samples = 1.0  # i.e., the maximum ratio.
    elif isinstance(max_samples, int):
        if not compare_to_row_count:
            # Without the training data's row count, an absolute sample count cannot be judged, so it isn't reported.
            # Making the comparison with row count optional ensures that you can evaluate this rule strictly
            # as a "hyperparameter" rule and not as a data rule.
            return True
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)
        labels = kwargs.get(keyword=_LABEL_PARAMETER)
        if not isinstance(labels, nodes.NodeNG):
            raise TypeError("labels must be astroid.nodes.NodeNG")
        row_count = context.state.property_resolver.get_property(node=labels, property="row_count", with_any_column=True)
        if not isinstance(row_count, float | int):
            raise TypeError("row_count must be a float or integer.")
        row_count = int(row_count)
        max_samples = max_samples / row_count
    reasonably_small = max_samples < max_fraction_of_rows
    return reasonably_small


@rule(rule_id="RFC-0105", api_endpoint=_FIT_ENDPOINT, tags=["data", "tosem-d5", "tosem"])
def no_missing_feature_data(context: RuleEvaluationContext) -> bool:
    """
    'Random forests have been shown to be biased towards features
    with missing data when these features are otherwise uninformative.
    It is therefore recommended to actively handle missing data through,
    e.g., imputation. (see C. Strobl et al. 2007. Unbiased split
    selection for classification trees based on the Gini Index.)'
    """
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if constructor is None or not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not find constructor.")
    expected = {"criterion": ["gini"]}
    uses_gini = has_expected_parameters(constructor, context, expected_parameters=expected)
    if not uses_gini:
        return True
    has_no_missing_data = no_missing_data(context=context, data_parameter=_PREDICTOR_PARAMETER)
    return has_no_missing_data


@rule(rule_id="RFC-0106", api_endpoint=_FIT_ENDPOINT, tags=["data", "hyperparameter", "tosem-d3", "tosem"])
def no_unconstrained_trees(context: RuleEvaluationContext) -> bool:
    """
    The subtrees used in random forest models grow very large when you
    train them on large datasets, making them performance
    inefficient and likely to overfit. It is recommended to manage this
    size tuning the following hyperparameters: max_leaf_nodes, max_depth,
    and min_samples_leaf. (see scikit-learn (#8594, #8721))
    """
    # Check prerequisites.
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if constructor is None or not isinstance(constructor, nodes.Call):
        raise RuntimeError("Could not find constructor.")
    target_params = ["max_leaf_nodes", "max_depth", "min_samples_leaf"]
    all_expected: list[dict] = [{param: SetToAnything} for param in target_params]
    # TODO: `SetToAnything` counts explicitly passed unconstrained values (e.g., `max_depth=None`) as constraints (#91).
    trees_are_constrained = any(
        has_expected_parameters(constructor, context, expected_parameters=expected) for expected in all_expected
    )
    if trees_are_constrained:
        return True

    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    features = kwargs.get(keyword=_PREDICTOR_PARAMETER)
    if not isinstance(features, nodes.NodeNG):
        raise TypeError("features must be astroid.nodes.NodeNG, not", type(features))
    row_count = context.state.property_resolver.get_property(node=features, property="row_count", with_any_column=True)
    # A pragmatic threshold. With the default hyperparameters, trees grow until every leaf is pure, so their size grows
    # with the data (scikit-learn #8594, #8721). It grows about linearly with the number of rows, without a jump at any
    # row count: a default forest of 100 trees takes roughly 0.1-0.2 GB on 100,000 rows (pickled, with scikit-learn
    # 1.7.0, 10 features, and binary labels with 1-30% label noise). The threshold matches where scikit-learn's guide
    # to choosing an estimator separates large datasets ("<100K samples", see
    # https://scikit-learn.org/1.7/machine_learning_map.html).
    minimum_row_count = 100_000
    if row_count < minimum_row_count:
        return True
    hyperparams = context.state.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    # TODO: This repeats the `trees_are_constrained` check above, so `is_managed` is always False here (#91).
    is_managed = any(not hyperparams.is_default_kwarg(keyword=p) for p in target_params)
    return is_managed


@rule(rule_id="RFC-0107", api_endpoint=_FIT_ENDPOINT, tags=["data", "hyperparameter", "tosem-d4", "tosem"])
def no_disproportionate_feature_count(context: RuleEvaluationContext) -> bool:
    """
    Datasets with a high number of features generally benefit from an increased
    number of randomly selected features that are used to train subtrees.
    (see P. Probst et al. 2019. Hyperparameters and tuning strategies for random forest.)
    """

    # Inspiration for the selected heuristic:
    #   - The "madelon" example in "Probst et al. 2019". with k=500 and prop=sqrt(k) being way too low
    #   - the results of "Genuer et al. 2008" showing that k/3 is always better for k>500
    # and the results
    min_column_count = 500
    min_prop_ratio = 1 / 3
    max_prop_ratio = 1.0

    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    features = kwargs.get(keyword=_PREDICTOR_PARAMETER)
    if not isinstance(features, nodes.NodeNG):
        raise TypeError("features must be astroid.nodes.NodeNG")
    column_count = context.state.property_resolver.get_property(node=features, property="column_count", with_any_column=True)
    if column_count < min_column_count:
        return True
    hyperparams = context.state.call_tracer.get_constructor_kwargs_of_unsafe(context.call_node)
    max_features = hyperparams.get_const(keyword="max_features")
    max_features = __map_max_features_to_number(max_features, column_count)
    mf_ratio = max_features / column_count
    high_enough = min_prop_ratio <= mf_ratio and mf_ratio <= max_prop_ratio
    return high_enough


@rule(rule_id="RFC-0108", api_endpoint=_FIT_ENDPOINT, tags=["data", "tosem-d2", "tosem"])
def no_high_feature_correlation(context: RuleEvaluationContext) -> bool:
    """
    The importance metric is known to be unreliable when features are correlated with
    each other. (see Nicodemus et al. 2010. The behaviour of random forest permutation-based
    variable importance measures under predictor correlation.)
    """
    # TODO: Add this rule to RandomForestClassifier.feature_importances_ and sklearn.inspection.permutation_importance
    # (#96).
    # Spearman's rank correlation suits trees, which split on the order of a feature's values: features with a monotonic
    # relationship are interchangeable for a tree. It also makes no assumptions about how the data is distributed.
    low_enough = no_high_pairwise_spearman_correlation(
        data_parameter=_PREDICTOR_PARAMETER,
        context=context,
        # Akoglu (2018, Table 1) compares three interpretation scales for Pearson's and Spearman's coefficients. ±0.8 is
        # the smallest coefficient that all three call at least strong, and two of them call it very strong. The scales
        # rate the magnitude of a coefficient, regardless of its sign. (see H. Akoglu. 2018. User's guide to correlation
        # coefficients. Turkish Journal of Emergency Medicine 18(3).)
        max_correlation_threshold=0.8,
    )
    return low_enough


@rule(rule_id="RFC-0201", api_endpoint=_FIT_ENDPOINT, tags=["structural"])
def use_cross_validation(context: RuleEvaluationContext) -> bool:
    """
    Random forests can overfit when they are trained without cross-validation.
    (see scikit-learn, and B. Efron. 2020. Prediction, Estimation, and Attribution)
    """
    # TODO: This rule isn't evaluated when the forest is never fitted directly (e.g., only through a wrapper), so it
    # might belong on the constructor instead (#96).
    return estimator_uses_cross_validation(context)


@multi_rule(
    rule_id="RFC-0202",
    tags=["structural", "tosem-s5", "tosem"],
    api=_CONSTR_ENDPOINT,
    endpoints=["apply", "decision_path", "predict", "predict_log_proba", "predict_proba", "score"],
)
def no_unequal_data_preprocessing(context: RuleEvaluationContext) -> bool:
    """
    The train and test pipelines should be implemented identically.
    Every preprocessing step should be fitted using the training data,
    after which that fitted model is applied to the test data
    (see demircioglu_measuring_2021, maleki_generalizability_2023,
    kapoor_leakage_2023).
    """
    is_equal = no_unequal_data_preprocessing_between_pipelines(context)
    return is_equal


@multi_rule(
    rule_id="RFC-0203",
    tags=["structural", "tosem-s2", "tosem"],
    api=_CONSTR_ENDPOINT,
    endpoints=["apply", "decision_path", "predict", "predict_log_proba", "predict_proba", "score"],
)
def random_train_and_validation_data(context: RuleEvaluationContext) -> bool:
    """
    Validating your model on data that overlaps with its training data overestimates how well it
    generalizes. Additionally, using non-random samples to train and validate your model might make
    your model susceptible to, for example, concept drift within your dataset due to, e.g., grouping
    effects. Randomly splitting your data without overlap can mitigate this risk: the validation data
    should come from a different output of the same random split as the training data (e.g., of the
    same `train_test_split` call, without `shuffle=False`, or the folds of a cross-validation splitter),
    or be loaded from a separate file.
    Validating on exactly the training data is reported by RFC-0207 instead (see efron_prediction_2020).
    """
    is_random = use_random_train_and_test_data(
        context,
        fit_endpoints=(_FIT_ENDPOINT,),
        train_data_parameter=_PREDICTOR_PARAMETER,
        test_data_parameter=_PREDICTOR_PARAMETER,
    )
    return is_random


@multi_rule(
    rule_id="RFC-0206",
    tags=["structural", "tosem-s4", "tosem"],
    api="sklearn.metrics",
    endpoints=_ALL_EVALUATION_METRIC_FUNCTIONS,
)
def no_invalid_classification_metrics(context: RuleEvaluationContext) -> bool:
    """Metrics applied to RandomForestClassifier predictions must suit classification."""
    return no_invalid_evaluation_metrics(
        context, config=SKLEARN_CLASSIFICATION_METRIC_CONFIG, predictor_constructors=_PREDICTOR_CONSTRUCTORS
    )


@multi_rule(
    rule_id="RFC-0208",
    tags=["structural", "tosem-s4", "tosem"],
    api="sklearn.model_selection",
    endpoints=[
        "cross_val_score",
        "cross_validate",
        "GridSearchCV",
        "RandomizedSearchCV",
        "learning_curve",
        "permutation_test_score",
        "validation_curve",
    ],
)
def no_invalid_model_selection_scoring(context: RuleEvaluationContext) -> bool:
    """RandomForestClassifier model selection must use classification-compatible scoring."""
    return no_invalid_scoring_metric(
        context, config=SKLEARN_CLASSIFICATION_SCORING_CONFIG, predictor_constructors=_PREDICTOR_CONSTRUCTORS
    )


@multi_rule(
    rule_id="RFC-0207",
    tags=["structural", "tosem-s6", "tosem"],
    api=_CONSTR_ENDPOINT,
    endpoints=["apply", "decision_path", "predict", "predict_log_proba", "predict_proba", "score"],
)
def no_missing_validation(context: RuleEvaluationContext) -> bool:
    """RandomForestClassifier must be evaluated on data distinct from its training data."""
    return uses_distinct_validation_data(
        context,
        fit_endpoints=tuple(f"{constructor}.fit" for constructor in _PREDICTOR_CONSTRUCTORS),
        training_data_parameter="X",
        validation_data_parameter="X",
    )


# ── Wrapper training rules ───────────────────────────────────────────────────
#
# When a script trains its forest only through a wrapper API (e.g., `cross_val_score(rf, X, y)` or
# `GridSearchCV(rf, grid).fit(X, y)`), `RandomForestClassifier.fit` is never called in the script, so the fit
# rules above never run. The rules in this section call a subset of those fit rules **manually** at the wrapper
# call instead. This is cumbersome: every forwarded rule needs its own function for every wrapper API, and the
# same would be needed for every other estimator.
#
# TODO: A generic mechanism would be preferable: the rule evaluator would resolve the wrapped estimator, look up its
# `.fit` rules in the rule registry, and evaluate them at the wrapper call (#96).
#
# Only RFC-0101, RFC-0108, and RFC-0109 are forwarded, because they read nothing but `X`/`y` from the call, and
# every wrapper below names those parameters `X` and `y`. The other fit rules get the forest's constructor from
# `context.call_node`, which points at the wrapper here (e.g., at `GridSearchCV(...)` instead of the forest), or
# need `sample_weight`, which wrappers pass differently. Forwarding them needs the constructor and kwargs to be
# provided through `RuleEvaluationContext` first.
#
# TODO: Wrappers that are deliberately not covered (#96):
# - `Pipeline.fit`, and forests inside pipelines in any wrapper: the forest is trained on transformed `X`.
# - `VotingClassifier`, `StackingClassifier`, `BaggingClassifier`: estimators are passed as lists or are
#   subsampled, so finding the forest is harder.
# - `OneVsRestClassifier`, `MultiOutputClassifier`: `y` is transformed before the forest sees it, so RFC-0101
#   would be wrong.
# - `SequentialFeatureSelector`: fits the forest on feature subsets, not on the full `X`.
# - `HalvingGridSearchCV`, `HalvingRandomSearchCV`: experimental, and need
#   `sklearn.experimental.enable_halving_search_cv` to import.
# - `sklearn.inspection.permutation_importance`: doesn't train the forest. RFC-0108 is relevant there, but as a
#   separate rule (see #96).
# - Refits through `best_estimator_`.

# Function wrappers: the estimator is the `estimator` argument of the call itself.
_CROSS_VAL_SCORE_ENDPOINT = "sklearn.model_selection.cross_val_score"
_CROSS_VALIDATE_ENDPOINT = "sklearn.model_selection.cross_validate"
_CROSS_VAL_PREDICT_ENDPOINT = "sklearn.model_selection.cross_val_predict"
_LEARNING_CURVE_ENDPOINT = "sklearn.model_selection.learning_curve"
_VALIDATION_CURVE_ENDPOINT = "sklearn.model_selection.validation_curve"
_PERMUTATION_TEST_SCORE_ENDPOINT = "sklearn.model_selection.permutation_test_score"

# Method wrappers: the estimator is the `estimator` argument of the constructor of the object whose method is called.
_GRID_SEARCH_ENDPOINT = "sklearn.model_selection.GridSearchCV"
_RANDOMIZED_SEARCH_ENDPOINT = "sklearn.model_selection.RandomizedSearchCV"
_TUNED_THRESHOLD_ENDPOINT = "sklearn.model_selection.TunedThresholdClassifierCV"
_CALIBRATED_CLASSIFIER_ENDPOINT = "sklearn.calibration.CalibratedClassifierCV"
_RFE_ENDPOINT = "sklearn.feature_selection.RFE"
_RFECV_ENDPOINT = "sklearn.feature_selection.RFECV"
_SELECT_FROM_MODEL_ENDPOINT = "sklearn.feature_selection.SelectFromModel"
_CLASS_WRAPPER_ENDPOINTS = (
    _GRID_SEARCH_ENDPOINT,
    _RANDOMIZED_SEARCH_ENDPOINT,
    _TUNED_THRESHOLD_ENDPOINT,
    _CALIBRATED_CLASSIFIER_ENDPOINT,
    _RFE_ENDPOINT,
    _RFECV_ENDPOINT,
    _SELECT_FROM_MODEL_ENDPOINT,
)

_GRID_SEARCH_FIT_ENDPOINT = f"{_GRID_SEARCH_ENDPOINT}.fit"
_RANDOMIZED_SEARCH_FIT_ENDPOINT = f"{_RANDOMIZED_SEARCH_ENDPOINT}.fit"
_TUNED_THRESHOLD_FIT_ENDPOINT = f"{_TUNED_THRESHOLD_ENDPOINT}.fit"
_CALIBRATED_CLASSIFIER_FIT_ENDPOINT = f"{_CALIBRATED_CLASSIFIER_ENDPOINT}.fit"
_RFE_FIT_ENDPOINT = f"{_RFE_ENDPOINT}.fit"
_RFECV_FIT_ENDPOINT = f"{_RFECV_ENDPOINT}.fit"
_SELECT_FROM_MODEL_FIT_ENDPOINT = f"{_SELECT_FROM_MODEL_ENDPOINT}.fit"

_ESTIMATOR_PARAMETER = "estimator"


def _wrapper_trains_random_forest(context: RuleEvaluationContext) -> bool:
    """
    Returns whether the wrapper API called at `context.call_node` trains a RandomForestClassifier
    directly on the `X` and `y` passed to that call (or, for a method other than `fit`, to the
    wrapper's `fit` call). Forests inside pipelines are not accepted, as these are trained on
    transformed data. Raises when tracing fails.
    """
    wrapper_class = context.rule.api_endpoint.rsplit(sep=".", maxsplit=1)[0]
    if wrapper_class in _CLASS_WRAPPER_ENDPOINTS:
        # Object wrapper: the estimator is passed to the constructor of the object whose method is called.
        # e.g., GridSearchCV.fit; where the estimator is passed in the constructor, not in the call.
        constructor = context.state.call_tracer.get_constructor_of(context.call_node)
        constructor = check_type(constructor, nodes.Call)
        kwargs = context.state.node_kwarg_resolver.get(constructor)
        if context.rule.api_endpoint == _SELECT_FROM_MODEL_FIT_ENDPOINT and not kwargs.is_default_kwarg(keyword="prefit"):
            if kwargs.get_const(keyword="prefit") is True:
                return False  # With `prefit=True`, `SelectFromModel.fit` does not train the forest.
    else:
        # Function wrapper: the estimator is an argument of the call itself.
        # e.g., sklearn.model_selection.cross_val_score, where the estimator is passed to the call.
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)

    estimator = kwargs.get_node(keyword=_ESTIMATOR_PARAMETER)
    if isinstance(estimator, nodes.Name):
        estimator = context.state.data_tracer.resolve_to_assigned_value_node(estimator)
    if not isinstance(estimator, nodes.Call):
        raise NotImplementedError("Only estimators constructed by a call can be identified as a forest.")

    estimator_name = context.state.call_name_resolver.resolve(estimator)
    if estimator_name is None:
        return False  # Unresolvable estimators cannot be identified as a forest.
    # Methods returning the forest itself (e.g., `rf = rf.set_params(...)`) start with the constructor's name.
    # TODO: Load and evaluate the relevant rules of the resolved estimator here, rather than only identifying a forest
    # (#96).
    is_random_forest = estimator_name == _CONSTR_ENDPOINT or estimator_name.startswith(f"{_CONSTR_ENDPOINT}.")
    return is_random_forest


def _evaluate_if_on_random_forest(func: Callable[[RuleEvaluationContext], bool], context: RuleEvaluationContext) -> bool:
    if not _wrapper_trains_random_forest(context):
        return True  # The wrapped estimator is not a RandomForestClassifier trained on this call's data.
    is_valid = func(context)
    return is_valid


# cross_val_score


@rule(
    rule_id="CVS-0101",
    api_endpoint=_CROSS_VAL_SCORE_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_cross_val_score(context: RuleEvaluationContext) -> bool:
    # TODO: The inherited description doesn't say that the rule is evaluated on folds of the dataset (#96).
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="CVS-0108",
    api_endpoint=_CROSS_VAL_SCORE_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_cross_val_score(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="CVS-0109",
    api_endpoint=_CROSS_VAL_SCORE_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_cross_val_score(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# cross_validate


@rule(
    rule_id="CVT-0101",
    api_endpoint=_CROSS_VALIDATE_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_cross_validate(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="CVT-0108",
    api_endpoint=_CROSS_VALIDATE_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_cross_validate(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="CVT-0109",
    api_endpoint=_CROSS_VALIDATE_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_cross_validate(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# cross_val_predict


@rule(
    rule_id="CVP-0101",
    api_endpoint=_CROSS_VAL_PREDICT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_cross_val_predict(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="CVP-0108",
    api_endpoint=_CROSS_VAL_PREDICT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_cross_val_predict(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="CVP-0109",
    api_endpoint=_CROSS_VAL_PREDICT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_cross_val_predict(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# learning_curve


@rule(
    rule_id="LCU-0101",
    api_endpoint=_LEARNING_CURVE_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_learning_curve(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="LCU-0108",
    api_endpoint=_LEARNING_CURVE_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_learning_curve(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="LCU-0109",
    api_endpoint=_LEARNING_CURVE_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_learning_curve(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# validation_curve


@rule(
    rule_id="VCU-0101",
    api_endpoint=_VALIDATION_CURVE_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_validation_curve(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="VCU-0108",
    api_endpoint=_VALIDATION_CURVE_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_validation_curve(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="VCU-0109",
    api_endpoint=_VALIDATION_CURVE_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_validation_curve(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# permutation_test_score


@rule(
    rule_id="PTS-0101",
    api_endpoint=_PERMUTATION_TEST_SCORE_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_permutation_test_score(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="PTS-0108",
    api_endpoint=_PERMUTATION_TEST_SCORE_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_permutation_test_score(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="PTS-0109",
    api_endpoint=_PERMUTATION_TEST_SCORE_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_permutation_test_score(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# GridSearchCV


@rule(
    rule_id="GCV-0101",
    api_endpoint=_GRID_SEARCH_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_grid_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="GCV-0108",
    api_endpoint=_GRID_SEARCH_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_grid_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="GCV-0109",
    api_endpoint=_GRID_SEARCH_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_grid_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# RandomizedSearchCV


@rule(
    rule_id="RSC-0101",
    api_endpoint=_RANDOMIZED_SEARCH_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_randomized_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="RSC-0108",
    api_endpoint=_RANDOMIZED_SEARCH_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_randomized_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="RSC-0109",
    api_endpoint=_RANDOMIZED_SEARCH_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_randomized_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# TunedThresholdClassifierCV


@rule(
    rule_id="TTC-0101",
    api_endpoint=_TUNED_THRESHOLD_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_tuned_threshold_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="TTC-0108",
    api_endpoint=_TUNED_THRESHOLD_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_tuned_threshold_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="TTC-0109",
    api_endpoint=_TUNED_THRESHOLD_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_tuned_threshold_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# CalibratedClassifierCV


@rule(
    rule_id="CCV-0101",
    api_endpoint=_CALIBRATED_CLASSIFIER_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_calibrated_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="CCV-0108",
    api_endpoint=_CALIBRATED_CLASSIFIER_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_calibrated_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="CCV-0109",
    api_endpoint=_CALIBRATED_CLASSIFIER_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_calibrated_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# RFE


@rule(
    rule_id="RFE-0101",
    api_endpoint=_RFE_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_rfe(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="RFE-0108",
    api_endpoint=_RFE_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_rfe(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="RFE-0109",
    api_endpoint=_RFE_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_rfe(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# RFECV


@rule(
    rule_id="RFECV-0101",
    api_endpoint=_RFECV_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_rfecv(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="RFECV-0108",
    api_endpoint=_RFECV_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_rfecv(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="RFECV-0109",
    api_endpoint=_RFECV_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_rfecv(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# SelectFromModel


@rule(
    rule_id="SFM-0101",
    api_endpoint=_SELECT_FROM_MODEL_FIT_ENDPOINT,
    tags=["data", "tosem-d7", "tosem"],
    inherit_description_from=no_high_unique_features,
)
def no_high_unique_features_in_select_from_model(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_unique_features, context)


@rule(
    rule_id="SFM-0108",
    api_endpoint=_SELECT_FROM_MODEL_FIT_ENDPOINT,
    tags=["data", "tosem-d2", "tosem"],
    inherit_description_from=no_high_feature_correlation,
)
def no_high_feature_correlation_in_select_from_model(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_high_feature_correlation, context)


@rule(
    rule_id="SFM-0109",
    api_endpoint=_SELECT_FROM_MODEL_FIT_ENDPOINT,
    tags=["data", "tosem-d6", "tosem"],
    inherit_description_from=no_unequal_feature_cardinalities,
)
def no_unequal_feature_cardinalities_in_select_from_model(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(no_unequal_feature_cardinalities, context)


# ── Wrapper evaluation rules ─────────────────────────────────────────────────
#
# The method wrappers above that train a RandomForestClassifier also evaluate it: their predict-like methods call those
# of the fitted forest. As for a forest that is used directly, the data passed to these methods must not overlap with
# the data passed to the wrapper's `fit` call (RFC-0203). Wrappers that cross-validate internally (e.g., `GridSearchCV`)
# only do so to select or calibrate the model, and then train it on all of the data passed to `fit`; hence, their
# cross-validation doesn't separate that data from the data that they are evaluated on.
#
# Only the predict-like methods that the wrappers delegate to the forest are covered (scikit-learn 1.7). Their
# `decision_function` and `score_samples` raise for a forest, which has neither, and `SelectFromModel` has no
# predict-like methods.

_WRAPPER_EVALUATION_ENDPOINTS = ("predict", "predict_log_proba", "predict_proba", "score")
_CALIBRATED_CLASSIFIER_EVALUATION_ENDPOINTS = ("predict", "predict_proba", "score")


def _random_train_and_validation_data_in_wrapper(context: RuleEvaluationContext) -> bool:
    wrapper_endpoint = context.rule.api_endpoint.rsplit(sep=".", maxsplit=1)[0]
    is_random = use_random_train_and_test_data(
        context,
        fit_endpoints=(f"{wrapper_endpoint}.fit",),
        train_data_parameter=_PREDICTOR_PARAMETER,
        test_data_parameter=_PREDICTOR_PARAMETER,
    )
    return is_random


@multi_rule(
    rule_id="GCV-0203",
    api=_GRID_SEARCH_ENDPOINT,
    endpoints=_WRAPPER_EVALUATION_ENDPOINTS,
    tags=["structural", "tosem-s2", "tosem"],
    inherit_description_from=random_train_and_validation_data,
)
def random_train_and_validation_data_in_grid_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(_random_train_and_validation_data_in_wrapper, context)


@multi_rule(
    rule_id="RSC-0203",
    api=_RANDOMIZED_SEARCH_ENDPOINT,
    endpoints=_WRAPPER_EVALUATION_ENDPOINTS,
    tags=["structural", "tosem-s2", "tosem"],
    inherit_description_from=random_train_and_validation_data,
)
def random_train_and_validation_data_in_randomized_search(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(_random_train_and_validation_data_in_wrapper, context)


@multi_rule(
    rule_id="TTC-0203",
    api=_TUNED_THRESHOLD_ENDPOINT,
    endpoints=_WRAPPER_EVALUATION_ENDPOINTS,
    tags=["structural", "tosem-s2", "tosem"],
    inherit_description_from=random_train_and_validation_data,
)
def random_train_and_validation_data_in_tuned_threshold_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(_random_train_and_validation_data_in_wrapper, context)


@multi_rule(
    rule_id="CCV-0203",
    api=_CALIBRATED_CLASSIFIER_ENDPOINT,
    endpoints=_CALIBRATED_CLASSIFIER_EVALUATION_ENDPOINTS,
    tags=["structural", "tosem-s2", "tosem"],
    inherit_description_from=random_train_and_validation_data,
)
def random_train_and_validation_data_in_calibrated_classifier(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(_random_train_and_validation_data_in_wrapper, context)


@multi_rule(
    rule_id="RFE-0203",
    api=_RFE_ENDPOINT,
    endpoints=_WRAPPER_EVALUATION_ENDPOINTS,
    tags=["structural", "tosem-s2", "tosem"],
    inherit_description_from=random_train_and_validation_data,
)
def random_train_and_validation_data_in_rfe(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(_random_train_and_validation_data_in_wrapper, context)


@multi_rule(
    rule_id="RFECV-0203",
    api=_RFECV_ENDPOINT,
    endpoints=_WRAPPER_EVALUATION_ENDPOINTS,
    tags=["structural", "tosem-s2", "tosem"],
    inherit_description_from=random_train_and_validation_data,
)
def random_train_and_validation_data_in_rfecv(context: RuleEvaluationContext) -> bool:
    return _evaluate_if_on_random_forest(_random_train_and_validation_data_in_wrapper, context)
