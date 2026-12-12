from collections.abc import Iterator
from contextlib import contextmanager
from textwrap import dedent
from typing import Any, Literal, TypeAlias
from unittest.mock import patch

import astroid.nodes as nodes

from dille.tracing.property_resolver import PropertyResolver
from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_not_adds_messages_from,
    assert_not_adds_messages_with_pattern,
)

MAX_SAMPLES_RULE_ID = "RFC-0104"
EXPLICIT_MAX_SAMPLES_RULE_ID = "RFC-0110"
DATA_MAX_SAMPLES_RULE_ID = "RFC-0111"
UNCONSTRAINED_TREES_RULE_ID = "RFC-0106"
DISPROPORTIONATE_FEATURE_COUNT_RULE_ID = "RFC-0107"
IMBALANCE_RULE_ID = "RFC-0102"
MAX_FEATURES_RULE_ID = "RFC-0103"
NONLEAKY_RULE_PREFIX = "RFC-0202"
NONLEAKY_RULE_PATTERN = f"{NONLEAKY_RULE_PREFIX}-.*"
TRAIN_TEST_RULE_PREFIX = "RFC-0203"
TRAIN_TEST_RULE_PATTERN = f"{TRAIN_TEST_RULE_PREFIX}-.*"
HUGE_FOREST = "RFC-0017"


class TestRandomForestClassifier(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [
        MAX_SAMPLES_RULE_ID,
        EXPLICIT_MAX_SAMPLES_RULE_ID,
        DATA_MAX_SAMPLES_RULE_ID,
        UNCONSTRAINED_TREES_RULE_ID,
        DISPROPORTIONATE_FEATURE_COUNT_RULE_ID,
        IMBALANCE_RULE_ID,
        NONLEAKY_RULE_PREFIX,
        TRAIN_TEST_RULE_PREFIX,
        HUGE_FOREST,
    ]

    def test_reports_max_samples_at_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=0.9")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(MAX_SAMPLES_RULE_ID, fit.value))

    def test_allows_max_samples_below_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, MAX_SAMPLES_RULE_ID)

    def test_allows_max_samples_just_below_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=0.85")
        self.walk_script(script)

        for rule_id in [MAX_SAMPLES_RULE_ID, EXPLICIT_MAX_SAMPLES_RULE_ID, DATA_MAX_SAMPLES_RULE_ID]:
            assert_not_adds_messages_with_pattern(self, rule_id)

    def test_reports_default_max_samples(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace(", max_samples=0.6", "")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(MAX_SAMPLES_RULE_ID, fit.value))

    def test_reports_explicit_max_samples_at_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=0.9")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(EXPLICIT_MAX_SAMPLES_RULE_ID, fit.value))

    def test_reports_explicit_max_samples_set_to_the_default(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=None")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(EXPLICIT_MAX_SAMPLES_RULE_ID, fit.value))

    def test_allows_default_max_samples_when_ignoring_defaults(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace(", max_samples=0.6", "")
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, EXPLICIT_MAX_SAMPLES_RULE_ID)

    def test_allows_explicit_max_samples_below_threshold(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, EXPLICIT_MAX_SAMPLES_RULE_ID)

    def test_allows_large_absolute_max_samples_without_comparing_to_the_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        # 9,000 of the 10,000 rows.
        script = script.replace("max_samples=0.6", "max_samples=9000")
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, MAX_SAMPLES_RULE_ID)
        assert_not_adds_messages_with_pattern(self, EXPLICIT_MAX_SAMPLES_RULE_ID)

    def test_reports_large_absolute_max_samples_compared_to_the_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        # 9,000 of the 10,000 rows.
        script = script.replace("max_samples=0.6", "max_samples=9000")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(DATA_MAX_SAMPLES_RULE_ID, fit.value))

    def test_allows_small_absolute_max_samples_compared_to_the_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        # 1,000 of the 10,000 rows.
        script = script.replace("max_samples=0.6", "max_samples=1000")
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, DATA_MAX_SAMPLES_RULE_ID)

    def test_reports_large_fractional_max_samples_compared_to_the_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=0.9")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(DATA_MAX_SAMPLES_RULE_ID, fit.value))

    def test_reports_default_max_samples_compared_to_the_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace(", max_samples=0.6", "")
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(DATA_MAX_SAMPLES_RULE_ID, fit.value))

    def test_allows_unconstrained_trees_for_small_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, UNCONSTRAINED_TREES_RULE_ID)

    def test_reports_unconstrained_trees_for_large_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args, **kwargs):
            if kwargs.get("property") == "row_count":
                return 100_000
            return original_get_property(*args, **kwargs)

        with patch.object(PropertyResolver, "get_property", get_property):
            ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(UNCONSTRAINED_TREES_RULE_ID, fit.value))

    def test_allows_disproportionate_feature_count_for_narrow_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, DISPROPORTIONATE_FEATURE_COUNT_RULE_ID)

    def test_reports_disproportionate_feature_count_for_wide_data(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args, **kwargs):
            if kwargs.get("property") == "column_count":
                return 500
            return original_get_property(*args, **kwargs)

        with patch.object(PropertyResolver, "get_property", get_property):
            ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(DISPROPORTIONATE_FEATURE_COUNT_RULE_ID, fit.value))

    def test_non_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        _ = self.walk_script(script)
        assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        ast = self.walk_script(script)

        rf_fit_call_expr = find_node(ast.body, is_included_filter=string_match("rf.fit"))
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=IMBALANCE_RULE_ID, node=rf_fit_call_expr.value)
        assert_adds_messages(self, expected_msg)

    def test_reports_class_imbalance_of_minority_class_beyond_two_largest_classes(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "imbalanced_multiclass_labels"])
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(IMBALANCE_RULE_ID, fit.value))

    def test_allows_balanced_multiclass_labels(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "multiclass_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)

    def test_allows_balanced_classes_besides_classes_without_samples(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args, **kwargs):
            if kwargs.get("property") == "value_counts":
                # E.g., the class counts after under-sampling a class to zero samples.
                return {0: 5000, 1: 5000, 2: 0}
            return original_get_property(*args, **kwargs)

        with patch.object(PropertyResolver, "get_property", get_property):
            self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)

    def test_identical_train_an_test_pipelines_is_correct(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf_3", ["numeric_uniform_dataset", "binary_labels"])
        _ = self.walk_script(script)
        assert_not_adds_messages_with_pattern(self, NONLEAKY_RULE_PATTERN)

    def test_identical_train_an_test_pipelines_is_incorrect(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf_2", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        rf_predict_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf.predict"))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=NONLEAKY_RULE_PATTERN, node=rf_predict_call_expr.value
        )  # type: ignore
        assert_adds_messages(self, expected_msg)

    def test_rf_train_test_split_with_train_data(self):
        """
        Tests that the train-test-split fault is not detected when the model is evaluated on exactly the training
        output of a split; that is missing validation (RFC-0207).
        """

        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        split_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf3.predict"))
        expected_msg_3 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_PATTERN, node=split_call_expr.value)
        got_msg = self.linter.release_messages()
        assert_not_adds_messages_from(got_msg, expected_msg_3)

    def test_allows_evaluation_on_unsplit_training_data(self) -> None:
        """
        Tests that the train-test-split fault is not detected when the model is evaluated on exactly the unsplit
        training data; that is missing validation (RFC-0207).
        """
        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        got_msg = self.linter.release_messages()

        rf_predict_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf1.predict"))
        unexpected_msg_1 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_PATTERN, node=rf_predict_call_expr.value)
        assert_not_adds_messages_from(got_msg, unexpected_msg_1)

    def test_rf_train_test_split_with_random_split(self):
        """
        Tests that the train-test-split fault is not detected when the model is trained and evaluated on
        different outputs of the same split.
        """
        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        got_msg = self.linter.release_messages()

        rf_predict_call_expr: nodes.Expr = find_node(ast.body, string_match("rf2.predict"))
        expected_msg_2 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_PATTERN, node=rf_predict_call_expr.value)
        assert_not_adds_messages_from(got_msg, expected_msg_2)

    def test_multi_split_rf(self):
        script = load_data_based_script("multi_fit_rf", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)
        got_msg = self.linter.release_messages()

        # pred_node = ast.body[16]
        rf_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf2.predict"))
        unexpected_msg = RegexMessageTest.from_node(msg_id_pattern=NONLEAKY_RULE_PATTERN, node=rf_fit_call_expr.value)
        assert_not_adds_messages_from(got_msg, unexpected_msg)

    def test_reports_huge_forest_at_threshold(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(n_estimators=1000)
            """)
        ast = self.walk_script(source)
        constructor = find_node(ast.body, string_match("RandomForestClassifier"))

        assert_adds_messages(self, RegexMessageTest.from_node(HUGE_FOREST, constructor.value))

    def test_allows_forest_below_threshold(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(n_estimators=999)
            """)
        self.walk_script(source)

        assert_not_adds_messages_with_pattern(self, HUGE_FOREST)


def _script_with_sample_weights(labels: str, *, fit_call: str) -> str:
    """Returns the `simple_rf` script trained on `labels` by `fit_call`, after computing balancing `weights`."""
    script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", labels])
    script = script.replace("import sklearn.ensemble", "import sklearn.ensemble\nimport sklearn.utils.class_weight")
    weights = '_balanced = "balanced"\nweights = sklearn.utils.class_weight.compute_sample_weight(_balanced, y)\n'
    script = script.replace(_RFC_FIT_CALL, weights + fit_call)
    return script


class TestNoClassImbalanceOnFitWithSampleWeights(DilleCheckerTestCase):
    """
    Sample weights passed to `fit`. These are almost never a constant, so their value isn't resolved: passing them
    explicitly counts as a deliberate choice, even when they are `None`.
    """

    RUN_SAFE = False
    TARGET_RULES = [IMBALANCE_RULE_ID]

    def test_allows_imbalanced_classes_with_sample_weights(self) -> None:
        fit_calls = [
            "res = rf.fit(X, y, sample_weight=weights)",
            "res = rf.fit(X, y, weights)",
            "_none = None\nres = rf.fit(X, y, sample_weight=_none)",
        ]
        for fit_call in fit_calls:
            script = _script_with_sample_weights("imbalanced_binary_labels", fit_call=fit_call)
            self.walk_script(script)

            assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)

    def test_allows_balanced_classes_with_sample_weights(self) -> None:
        # Sample weights have other uses than balancing classes (e.g., weighing recent samples more).
        script = _script_with_sample_weights("binary_labels", fit_call="res = rf.fit(X, y, sample_weight=weights)")
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)


def _simple_rf_script(hyperparameters: list[str]) -> str:
    """Returns the `simple_rf` script, of which the constructor is passed `hyperparameters` besides its own."""
    script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
    constructor_arguments = ", ".join(["random_state=42", "max_samples=0.6", *hyperparameters])
    script = script.replace("random_state=42, max_samples=0.6", constructor_arguments)
    return script


@contextmanager
def _patched_property(property_name: str, value: int) -> Iterator[None]:
    """Lets the property resolver return `value` for `property_name`, e.g., to emulate wide or large data."""
    original_get_property = PropertyResolver.get_property

    def get_property(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("property") == property_name:
            return value
        resolved = original_get_property(*args, **kwargs)
        return resolved

    with patch.object(PropertyResolver, "get_property", get_property):
        yield


class TestNoLargeMaxFeatures(DilleCheckerTestCase):
    """`max_features` compared to the number of columns of data that is not wide (100 columns)."""

    RUN_SAFE = False
    TARGET_RULES = [MAX_FEATURES_RULE_ID]

    def test_reports_large_max_features(self) -> None:
        cases = [["max_features=None"], ["max_features=0.5"], ["max_features=50"]]
        for hyperparameters in cases:
            script = _simple_rf_script(hyperparameters)
            with _patched_property("column_count", 100):
                ast = self.walk_script(script)
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(MAX_FEATURES_RULE_ID, fit.value))

    def test_allows_small_max_features(self) -> None:
        cases = [[], ['max_features="log2"'], ["max_features=0.3"], ["max_features=49"]]
        for hyperparameters in cases:
            script = _simple_rf_script(hyperparameters)
            with _patched_property("column_count", 100):
                self.walk_script(script)

            assert_not_adds_messages_with_pattern(self, MAX_FEATURES_RULE_ID)

    def test_allows_large_max_features_without_bootstrap(self) -> None:
        script = _simple_rf_script(["bootstrap=False", "max_features=None"])
        with _patched_property("column_count", 100):
            self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, MAX_FEATURES_RULE_ID)


class TestNoLargeMaxFeaturesOnWideData(DilleCheckerTestCase):
    """
    `max_features` on wide data (500 or more columns). Limiting the number of random features risks losing
    information there, so it isn't tested; RFC-0107 tests that it isn't too small instead.
    """

    RUN_SAFE = False
    TARGET_RULES = [MAX_FEATURES_RULE_ID]

    def test_allows_any_max_features_on_wide_data(self) -> None:
        for column_count in [500, 1000]:
            for hyperparameters in [[], ["max_features=0.4"], ["max_features=None"]]:
                script = _simple_rf_script(hyperparameters)
                with _patched_property("column_count", column_count):
                    self.walk_script(script)

                assert_not_adds_messages_with_pattern(self, MAX_FEATURES_RULE_ID)

    def test_reports_large_max_features_below_wide_data_threshold(self) -> None:
        script = _simple_rf_script(["max_features=None"])
        with _patched_property("column_count", 499):
            ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(MAX_FEATURES_RULE_ID, fit.value))


class TestNoUnconstrainedTreesWithExplicitHyperparameters(DilleCheckerTestCase):
    """
    Explicitly passed hyperparameters on large data (100,000 rows). Passing a size hyperparameter counts as a
    deliberate choice, even when its value leaves the trees unconstrained (e.g., `max_depth=None`).
    """

    RUN_SAFE = False
    TARGET_RULES = [UNCONSTRAINED_TREES_RULE_ID]

    def test_allows_explicitly_passed_unconstrained_values(self) -> None:
        cases = [["max_depth=None"], ["max_leaf_nodes=None"], ["min_samples_leaf=1"]]
        for hyperparameters in cases:
            script = _simple_rf_script(hyperparameters)
            with _patched_property("row_count", 100_000):
                self.walk_script(script)

            assert_not_adds_messages_with_pattern(self, UNCONSTRAINED_TREES_RULE_ID)

    def test_allows_values_that_constrain_trees(self) -> None:
        cases = [["max_depth=10"], ["max_leaf_nodes=100"], ["min_samples_leaf=5"], ["min_samples_leaf=0.01"]]
        for hyperparameters in cases:
            script = _simple_rf_script(hyperparameters)
            with _patched_property("row_count", 100_000):
                self.walk_script(script)

            assert_not_adds_messages_with_pattern(self, UNCONSTRAINED_TREES_RULE_ID)

    def test_reports_hyperparameters_that_dont_size_trees(self) -> None:
        for hyperparameters in [["n_estimators=10"], ['criterion="entropy"']]:
            script = _simple_rf_script(hyperparameters)
            with _patched_property("row_count", 100_000):
                ast = self.walk_script(script)
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(UNCONSTRAINED_TREES_RULE_ID, fit.value))


# ── Wrapper training rules ───────────────────────────────────────────────────

_RuleNumber: TypeAlias = Literal["0101", "0108", "0109"]
_RulePrefix: TypeAlias = Literal["CVS", "CVT", "CVP", "LCU", "VCU", "PTS", "GCV", "RSC", "TTC", "CCV", "RFE", "RFECV", "SFM"]

_RFC_FIT_CALL = "res = rf.fit(X, y)"

_ESTIMATOR = "<estimator>"

_WRAPPER_IMPORTS = (
    "import sklearn.calibration\n"
    "import sklearn.feature_selection\n"
    "import sklearn.model_selection\n"
    'param_grid = {"max_depth": [2, 4]}\n'
    "param_range = [2, 4]\n"
)

# Per wrapper: (source training `<estimator>` through the wrapper, substring identifying the wrapper call).
# The sources use distinct variable names, so all wrappers can be called in the same script.
_WRAPPER_SOURCES = dict(
    CVS=(f"res_cvs = sklearn.model_selection.cross_val_score({_ESTIMATOR}, X, y, cv=5)", "cross_val_score("),
    CVT=(f"res_cvt = sklearn.model_selection.cross_validate({_ESTIMATOR}, X, y)", "cross_validate("),
    CVP=(f"res_cvp = sklearn.model_selection.cross_val_predict({_ESTIMATOR}, X, y)", "cross_val_predict("),
    LCU=(f"res_lcu = sklearn.model_selection.learning_curve({_ESTIMATOR}, X, y)", "learning_curve("),
    VCU=(
        f'res_vcu = sklearn.model_selection.validation_curve({_ESTIMATOR}, X, y, param_name="max_depth", '
        "param_range=param_range)",
        "validation_curve(",
    ),
    PTS=(f"res_pts = sklearn.model_selection.permutation_test_score({_ESTIMATOR}, X, y)", "permutation_test_score("),
    GCV=(f"gcv = sklearn.model_selection.GridSearchCV({_ESTIMATOR}, param_grid)\nres_gcv = gcv.fit(X, y)", "gcv.fit("),
    RSC=(
        f"rsc = sklearn.model_selection.RandomizedSearchCV({_ESTIMATOR}, param_grid)\nres_rsc = rsc.fit(X, y)",
        "rsc.fit(",
    ),
    TTC=(
        f"ttc = sklearn.model_selection.TunedThresholdClassifierCV({_ESTIMATOR})\nres_ttc = ttc.fit(X, y)",
        "ttc.fit(",
    ),
    CCV=(f"ccv = sklearn.calibration.CalibratedClassifierCV({_ESTIMATOR})\nres_ccv = ccv.fit(X, y)", "ccv.fit("),
    RFE=(f"rfe = sklearn.feature_selection.RFE({_ESTIMATOR})\nres_rfe = rfe.fit(X, y)", "rfe.fit("),
    RFECV=(f"rfecv = sklearn.feature_selection.RFECV({_ESTIMATOR})\nres_rfecv = rfecv.fit(X, y)", "rfecv.fit("),
    SFM=(f"sfm = sklearn.feature_selection.SelectFromModel({_ESTIMATOR})\nres_sfm = sfm.fit(X, y)", "sfm.fit("),
)


def _build_wrapper_script(script_name: str, datasets: list[str], *, estimator: str, setup: str) -> str:
    """Replaces the RFC fit call in the script with calls to every wrapper, each training `estimator`."""
    script = load_data_based_script(script_name, datasets)
    wrapper_calls = "\n".join(source.replace(_ESTIMATOR, estimator) for source, _ in _WRAPPER_SOURCES.values())
    script = script.replace(_RFC_FIT_CALL, _WRAPPER_IMPORTS + setup + wrapper_calls)
    return script


# (script, violating datasets, passing script, passing datasets) per forwarded RFC rule number.
_RULE_FIXTURES = dict(
    [
        (
            "0101",
            (
                "simple_rf",
                ["numeric_uniform_dataset", "unique_labels"],
                "simple_rf",
                ["numeric_uniform_dataset", "binary_labels"],
            ),
        ),
        (
            "0108",
            (
                "simple_rf",
                ["spearman_correlated_data", "binary_labels"],
                "simple_rf",
                ["numeric_uniform_dataset", "binary_labels"],
            ),
        ),
        (
            "0109",
            (
                "simple_rf_unequal_feature_cardinalities",
                ["unequal_feature_cardinalities_100", "binary_labels"],
                "simple_rf_unequal_feature_cardinalities",
                ["unequal_feature_cardinalities_10", "binary_labels"],
            ),
        ),
    ]
)

_WRAPPER_RULE_PATTERN = r"(CVS|CVT|CVP|LCU|VCU|PTS|GCV|RSC|TTC|CCV|RFE|RFECV|SFM)-01(01|08|09)"

_WRAPPER_RULE_ENDPOINTS = dict(
    [
        ("CVS", "sklearn.model_selection.cross_val_score"),
        ("CVT", "sklearn.model_selection.cross_validate"),
        ("CVP", "sklearn.model_selection.cross_val_predict"),
        ("LCU", "sklearn.model_selection.learning_curve"),
        ("VCU", "sklearn.model_selection.validation_curve"),
        ("PTS", "sklearn.model_selection.permutation_test_score"),
        ("GCV", "sklearn.model_selection.GridSearchCV.fit"),
        ("RSC", "sklearn.model_selection.RandomizedSearchCV.fit"),
        ("TTC", "sklearn.model_selection.TunedThresholdClassifierCV.fit"),
        ("CCV", "sklearn.calibration.CalibratedClassifierCV.fit"),
        ("RFE", "sklearn.feature_selection.RFE.fit"),
        ("RFECV", "sklearn.feature_selection.RFECV.fit"),
        ("SFM", "sklearn.feature_selection.SelectFromModel.fit"),
    ]
)


class TestRandomForestClassifierWrapperRules(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [f"{prefix}-" for prefix in _WRAPPER_RULE_ENDPOINTS]

    def _assert_reports_at_all_wrappers(self, rule_number: _RuleNumber, *, estimator: str = "rf") -> None:
        script_name, datasets, _, _ = _RULE_FIXTURES[rule_number]
        script = _build_wrapper_script(script_name, datasets, estimator=estimator, setup="")
        if rule_number == "0108":
            # The default selection excludes x0, so it does not include the fixture's correlated pair x0/x1.
            script = script.replace('X = df[["x1", "x2", "x97"]]', 'X = df[["x0", "x1"]]')
        ast = self.walk_script(script)

        expected = [
            RegexMessageTest.from_node(f"{prefix}-{rule_number}", find_node(ast.body, string_match(wrapper_call)).value)
            for prefix, (_, wrapper_call) in _WRAPPER_SOURCES.items()
        ]
        assert_adds_messages(self, *expected)

    def _assert_allows_at_all_wrappers(self, rule_number: _RuleNumber) -> None:
        _, _, script_name, datasets = _RULE_FIXTURES[rule_number]
        script = _build_wrapper_script(script_name, datasets, estimator="rf", setup="")
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, _WRAPPER_RULE_PATTERN)

    def test_reports_high_unique_labels_at_all_wrappers(self) -> None:
        self._assert_reports_at_all_wrappers("0101")

    def test_allows_low_unique_labels_at_all_wrappers(self) -> None:
        self._assert_allows_at_all_wrappers("0101")

    def test_reports_high_feature_correlation_at_all_wrappers(self) -> None:
        self._assert_reports_at_all_wrappers("0108")

    def test_allows_uncorrelated_features_at_all_wrappers(self) -> None:
        self._assert_allows_at_all_wrappers("0108")

    def test_reports_unequal_feature_cardinalities_at_all_wrappers(self) -> None:
        self._assert_reports_at_all_wrappers("0109")

    def test_allows_equal_feature_cardinalities_at_all_wrappers(self) -> None:
        self._assert_allows_at_all_wrappers("0109")

    def test_reports_high_unique_labels_for_inline_constructor_at_all_wrappers(self) -> None:
        self._assert_reports_at_all_wrappers("0101", estimator="sklearn.ensemble.RandomForestClassifier()")

    def test_allows_violating_data_for_non_forest_estimator_at_all_wrappers(self) -> None:
        setup = "import sklearn.tree\ntree = sklearn.tree.DecisionTreeClassifier()\n"
        for script_name, datasets, _, _ in _RULE_FIXTURES.values():
            script = _build_wrapper_script(script_name, datasets, estimator="tree", setup=setup)
            self.walk_script(script)

            assert_not_adds_messages_with_pattern(self, _WRAPPER_RULE_PATTERN)

    def test_allows_violating_data_at_prefit_select_from_model(self) -> None:
        sfm = (
            "import sklearn.feature_selection\n"
            "sfm = sklearn.feature_selection.SelectFromModel(rf, prefit=True)\n"
            "res = sfm.fit(X, y)"
        )
        for script_name, datasets, _, _ in _RULE_FIXTURES.values():
            script = load_data_based_script(script_name, datasets)
            script = script.replace(_RFC_FIT_CALL, sfm)
            self.walk_script(script)

            assert_not_adds_messages_with_pattern(self, r"SFM-01(01|08|09)")


def test_covers_every_wrapper_endpoint_in_wrapper_tests() -> None:
    # NOTE: This is a test that tests our test configuration, as a sanity check
    # to make sure that the tested endpoints are also injected.
    assert list(_WRAPPER_SOURCES) == list(_WRAPPER_RULE_ENDPOINTS)
