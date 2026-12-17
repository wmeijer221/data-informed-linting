import math
from pathlib import Path
from textwrap import dedent
from typing import Any
from unittest.mock import patch

import astroid.nodes as nodes
import pytest

from dille.ast_transformation.transform import preprocess_pycode
from dille.tracing.property_resolver import PropertyResolver
from tests.resources.resource_management import get_dataset_path, load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages, assert_not_adds_messages_with_pattern

HIGH_UNIQUENESS = "RFC-0101"
CLASS_IMBALANCE = "RFC-0102"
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


class TestNoClassImbalance(DilleCheckerTestCase):
    """
    Class counts around the imbalance ratio threshold of 1.5. The counts are large enough that the χ² test finds their
    deviation from a uniform distribution significant, so the ratio alone decides whether the classes are imbalanced.
    """

    RUN_SAFE = False
    TARGET_RULES = [CLASS_IMBALANCE]

    def test_reports_class_imbalance_from_threshold(self) -> None:
        # Imbalance ratios of 1.5 (at the threshold) and 1.6.
        for value_counts in [{0: 4800, 1: 3200}, {0: 4800, 1: 3000}]:
            ast = self._walk_with_class_counts(value_counts)
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(CLASS_IMBALANCE, fit.value))

    def test_allows_class_imbalance_below_threshold(self) -> None:
        # An imbalance ratio of 1.4.
        self._walk_with_class_counts({0: 4200, 1: 3000})

        assert_not_adds_messages_with_pattern(self, CLASS_IMBALANCE)

    def _walk_with_class_counts(self, value_counts: dict[int, int]) -> nodes.Module:
        """Walks the `simple_rf` script, of which the labels that the forest is fitted on have `value_counts`."""
        script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        original_get_property = PropertyResolver.get_property

        def get_property(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("property") == "value_counts":
                return value_counts
            resolved = original_get_property(*args, **kwargs)
            return resolved

        with patch.object(PropertyResolver, "get_property", get_property):
            ast = self.walk_script(script)
        return ast


class TestNoClassImbalanceOfLabelsReadAsAttributes(DilleCheckerTestCase):
    """
    Labels that are read from their frame as an attribute (e.g., `y = df_labels.y`), which pandas reads as the subscript
    (`df_labels["y"]`) (#181). A column that is read as an attribute is a Series, so a dict maps its values.
    """

    RUN_SAFE = False
    TARGET_RULES = [CLASS_IMBALANCE]

    def test_reports_imbalanced_labels_read_as_an_attribute(self) -> None:
        for label_reads in _LABEL_READS:
            ast = self.walk_script(_script_with_label_reads(labels="imbalanced_binary_labels", label_reads=label_reads))
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(CLASS_IMBALANCE, fit.value))

    def test_allows_balanced_labels_read_as_an_attribute(self) -> None:
        for label_reads in _LABEL_READS:
            self.walk_script(_script_with_label_reads(labels="binary_labels", label_reads=label_reads))

            # The rule returns `True`: the classes are balanced.
            assert_not_adds_messages_with_pattern(self, CLASS_IMBALANCE)


# Reads of the labels: as an attribute, and mapped by a dict, directly and through a name.
_LABEL_READS = [
    "y = df_labels.y",
    'mapping = {0: "no", 1: "yes"}\ny = df_labels.y.map(mapping)',
    'column = df_labels.y\nmapping = {0: "no", 1: "yes"}\ny = column.map(mapping)',
]


def _script_with_label_reads(*, labels: str, label_reads: str) -> str:
    """Returns the `simple_rf` script, fitted on `labels`, which it reads from their frame by `label_reads`."""
    script = load_data_based_script("simple_rf", ["numeric_uniform_dataset", labels])
    subscript_read = 'y = df_labels["y"]'
    assert subscript_read in script
    script = script.replace(subscript_read, label_reads)
    return script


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


class TestNoMissingDataAfterColumnAssignments(DilleCheckerTestCase):
    """
    Missing values that are handled column by column (#157), in the loaded data before the features are selected and
    split, or in the features that are fitted on. The scripts are preprocessed, as only the preprocessing rewrites an
    in-place call on a column (e.g., `df["x1"].fillna(0, inplace=True)`) into a column assignment. The values are filled
    with constants: whether a computed value (e.g., `df["x1"].mean()`) is missing is not resolved, which silences the rule.
    """

    RUN_SAFE = False
    TARGET_RULES = [MISSING_FEATURE_DATA]

    def test_allows_missing_values_that_are_handled_column_by_column(self, tmp_path: Path) -> None:
        cases = [
            ('df["x1"] = df["x1"].fillna(0)\ndf["x2"] = df["x2"].fillna(0)\n', "", _SPLIT_FEATURES),
            ('df["x1"].fillna(0, inplace=True)\ndf["x2"].fillna(0, inplace=True)\n', "", _SPLIT_FEATURES),
            ('df["x1"].replace(np.nan, 0, inplace=True)\ndf["x2"].replace(np.nan, 0, inplace=True)\n', "", _SPLIT_FEATURES),
            ('df[["x1", "x2"]] = df[["x1", "x2"]].fillna(0)\n', "", _SPLIT_FEATURES),
            ("", 'X["x1"] = X["x1"].fillna(0)\nX["x2"] = X["x2"].fillna(0)\n', _ALL_FEATURES),
        ]
        for data_handling, feature_handling, fitted in cases:
            _walk_preprocessed(self, _column_handling_source(data_handling, feature_handling, fitted=fitted), tmp_path)

            assert_not_adds_messages_with_pattern(self, MISSING_FEATURE_DATA)

    def test_reports_missing_values_that_remain_after_column_assignments(self, tmp_path: Path) -> None:
        cases = [
            ('df["x1"] = df["x1"].fillna(0)\n', "", _SPLIT_FEATURES),
            (
                'df_raw = df.copy()\ndf["x1"] = df["x1"].fillna(0)\ndf["x2"] = df["x2"].fillna(0)\ndf = df_raw.copy()\n',
                "",
                _SPLIT_FEATURES,
            ),
            ("", 'X["x1"] = X["x1"].fillna(0)\n', _ALL_FEATURES),
        ]
        for data_handling, feature_handling, fitted in cases:
            source = _column_handling_source(data_handling, feature_handling, fitted=fitted)
            ast = _walk_preprocessed(self, source, tmp_path)
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(MISSING_FEATURE_DATA, fit.value))


class TestNoMissingDataAfterColumnsAccessedAsAttributes(DilleCheckerTestCase):
    """
    Missing values that are handled through columns that are read or assigned as attributes (e.g., `df.x1 = df.x1.fillna(0)`,
    as notebooks impute, #181 and #187). pandas reads and assigns `df.x1` as `df["x1"]`, so either syntax counts, like in
    `TestNoMissingDataAfterColumnAssignments`. Like there, the scripts are preprocessed.
    """

    RUN_SAFE = False
    TARGET_RULES = [MISSING_FEATURE_DATA]

    def test_allows_missing_values_that_are_handled_through_attributes(self, tmp_path: Path) -> None:
        cases = [
            ("df.x1 = df.x1.fillna(0)\ndf.x2 = df.x2.fillna(0)\n", "", _SPLIT_FEATURES),
            ('df["x1"] = df.x1.fillna(0)\ndf["x2"] = df.x2.fillna(0)\n', "", _SPLIT_FEATURES),
            ('df.x1 = df["x1"].fillna(0)\ndf.x2 = df["x2"].fillna(0)\n', "", _SPLIT_FEATURES),
            ("", "X.x1 = X.x1.fillna(0)\nX.x2 = X.x2.fillna(0)\n", _ALL_FEATURES),
        ]
        for data_handling, feature_handling, fitted in cases:
            _walk_preprocessed(self, _column_handling_source(data_handling, feature_handling, fitted=fitted), tmp_path)

            # The rule returns `True`: no feature has missing values after the fills.
            assert_not_adds_messages_with_pattern(self, MISSING_FEATURE_DATA)

    def test_reports_missing_values_that_remain_after_handling_through_attributes(self, tmp_path: Path) -> None:
        # Casting `x1` keeps its missing values, while `x2` is filled; only those of `x1` remain.
        cases = [
            ('df["x1"] = df.x1.astype("float64")\ndf.x2 = df.x2.fillna(0)\n', "", _SPLIT_FEATURES),
            ("", 'X.x1 = X.x1.astype("float64")\nX.x2 = X.x2.fillna(0)\n', _ALL_FEATURES),
        ]
        for data_handling, feature_handling, fitted in cases:
            source = _column_handling_source(data_handling, feature_handling, fitted=fitted)
            ast = _walk_preprocessed(self, source, tmp_path)
            fit = find_node(ast.body, string_match("rf.fit"))

            assert_adds_messages(self, RegexMessageTest.from_node(MISSING_FEATURE_DATA, fit.value))


def _walk_preprocessed(test_case: DilleCheckerTestCase, source: str, directory: Path) -> nodes.Module:
    preprocessed_source, _ = preprocess_pycode(source, directory)
    ast = test_case.walk_script(preprocessed_source)
    return ast


_SPLIT_FEATURES = "X_train, y_train"
_ALL_FEATURES = "X, y"


def _column_handling_source(data_handling: str, feature_handling: str, *, fitted: str) -> str:
    """
    Builds a script like that of #157, which handles the missing values of `x1` and `x2` in the loaded data
    (`data_handling`) or in the selected features (`feature_handling`), and fits on the `fitted` arguments. The
    categorical columns are not selected, as `color` has missing values as well.
    """
    data_path = get_dataset_path("mixed_dataset_with_missing_values")
    labels_path = get_dataset_path("binary_labels")
    header = dedent(f"""
        import numpy as np
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split

        df = pd.read_csv(r"{data_path}")
        labels = pd.read_csv(r"{labels_path}")
        """)
    selection = dedent("""
        X = df.drop(columns=["color", "size"])
        y = labels["y"]
        """)
    fit = dedent(f"""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
        rf = RandomForestClassifier()
        rf.fit({fitted})
        """)
    source = header + data_handling + selection + feature_handling + fit
    return source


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
