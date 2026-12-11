import math
from unittest.mock import patch

import pytest

from dille.tracing.property_resolver import PropertyResolver
from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

HIGH_UNIQUENESS = "RFC-0101"
MISSING_FEATURE_DATA = "RFC-0105"
HIGH_FEATURE_CORRELATION = "RFC-0108"
NON_NORMAL_SCALER_INPUT_PREFIX = "SS-0104"


class TestNoHighUniqueness(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [HIGH_UNIQUENESS]

    def test_reports_high_label_uniqueness(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "unique_labels"])
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(HIGH_UNIQUENESS, fit.value))

    def test_allows_low_label_uniqueness(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, HIGH_UNIQUENESS)

    def test_allows_high_label_uniqueness_at_small_row_count(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "unique_labels"])
        original_get_properties = PropertyResolver.get_properties

        def get_properties(*args, **kwargs):
            if kwargs.get("properties") == ["nunique", "row_count"]:
                return 20, 20
            return original_get_properties(*args, **kwargs)

        with patch.object(PropertyResolver, "get_properties", get_properties):
            self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, HIGH_UNIQUENESS)


class TestNoMissingData(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [MISSING_FEATURE_DATA]

    def test_reports_missing_feature_data_with_gini_criterion(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_dataset_with_missing_values", "binary_labels"])
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("rf.fit"))

        assert_adds_messages(self, RegexMessageTest.from_node(MISSING_FEATURE_DATA, fit.value))

    def test_allows_missing_feature_data_with_non_gini_criterion(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_dataset_with_missing_values", "binary_labels"])
        script = script.replace("max_samples=0.6", "max_samples=0.6, criterion='entropy'")
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, MISSING_FEATURE_DATA)


class TestNoHighPairwiseSpearmanCorrelation(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [HIGH_FEATURE_CORRELATION]

    def test_reports_high_feature_correlation(self) -> None:
        # `simple_rf` fits the forest on `x1`, `x2`, and `x97`, which aren't strongly correlated with each other, so the
        # forest is fitted on `x0` and `x1` instead, which are: positively in the first dataset, and negatively in the second.
        for dataset in ["spearman_correlated_data", "spearman_negatively_correlated_data"]:
            script = load_data_based_script("simple_rf", [dataset, "binary_labels"])
            script = script.replace('X = df[["x1", "x2", "x97"]]', 'X = df[["x0", "x1"]]')
            ast = self.walk_script(script)
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(HIGH_FEATURE_CORRELATION, fit.value))

    def test_allows_low_feature_correlation(self) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, HIGH_FEATURE_CORRELATION)

    def test_ignores_undefined_correlations(self) -> None:
        # The features are highly correlated, but their coefficients are retrieved as NaN (undefined).
        script = load_data_based_script("simple_rf", ["spearman_correlated_data", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args, **kwargs):
            correlations = original_get_property(*args, **kwargs)
            if kwargs.get("property") != "spearman":
                return correlations
            undefined_correlations = {column: math.nan for column in dict(correlations)}
            return undefined_correlations

        with patch.object(PropertyResolver, "get_property", get_property):
            self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, HIGH_FEATURE_CORRELATION)

    @pytest.mark.parametrize(
        "statement",
        [
            # An all-NaN column, which has no values.
            'X = X.reindex(columns=["x1", "x2", "x97", "added"])',
            # A constant column.
            'X = X.reindex(columns=["x1", "x2", "x97", "added"], fill_value=0)',
            # An all-NaN column that aligning the columns adds.
            'Z = df[["x3"]]\nX, Z = X.align(Z, join="outer", axis=1)',
        ],
    )
    def test_ignores_the_undefined_correlations_of_added_columns(self, statement: str) -> None:
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        script = script.replace('X = df[["x1", "x2", "x97"]]\n', f'X = df[["x1", "x2", "x97"]]\n{statement}\n')
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, HIGH_FEATURE_CORRELATION)


class TestIsNormallyDistributed(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [NON_NORMAL_SCALER_INPUT_PREFIX]

    def test_reports_uniformly_distributed_features(self) -> None:
        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        ast = self.walk_script(script)
        fit = find_node(ast.body, string_match("ss.fit"))
        transform = find_node(ast.body, string_match("ss.transform"))

        assert_adds_messages(
            self,
            RegexMessageTest.from_node(f"{NON_NORMAL_SCALER_INPUT_PREFIX}-.*", fit.value),
            RegexMessageTest.from_node(f"{NON_NORMAL_SCALER_INPUT_PREFIX}-.*", transform.value),
        )

    def test_allows_normally_distributed_features(self) -> None:
        script = load_data_based_script("simple_standard_scaler", ["numeric_normal_dataset"])
        self.walk_script(script)

        assert_not_adds_messages_with_pattern(self, f"{NON_NORMAL_SCALER_INPUT_PREFIX}-.*")
