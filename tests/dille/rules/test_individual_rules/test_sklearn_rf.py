"""Class which test ChainIndexingPandasChecker."""

import astroid.nodes as nodes

from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages,
    assert_adds_messages_from,
    assert_not_adds_messages_from,
    assert_not_adds_messages_with_pattern,
)

IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")

NONLEAKY_RULE_ID = get_pattern_for_definition("Non-leaky preprocessing")
TRAIN_TEST_RULE_ID = get_pattern_for_definition("Random training and validation data")


class TestSklearnRandomForest(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    RUN_SAFE = False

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

    def test_identical_train_an_test_pipelines_is_correct(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf_3", ["numeric_uniform_dataset", "binary_labels"])
        _ = self.walk_script(script)
        assert_not_adds_messages_with_pattern(self, NONLEAKY_RULE_ID)  # type: ignore

    def test_identical_train_an_test_pipelines_is_incorrect(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_rf_2", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        rf_predict_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf.predict"))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=NONLEAKY_RULE_ID, node=rf_predict_call_expr.value
        )  # type: ignore
        assert_adds_messages(self, expected_msg)

    def test_rf_train_test_split_with_train_data(self):
        """Tests whether the train-test-split fault is detected when the data is not split."""

        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        split_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf3.predict"))
        expected_msg_3 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_ID, node=split_call_expr.value)
        got_msg = self.linter.release_messages()
        assert_not_adds_messages_from(got_msg, expected_msg_3)

    def test_rf_train_test_split_no_random_split(self):
        """Tests whether the train-test-split fault is not detected when the data is split."""
        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        got_msg = self.linter.release_messages()

        # Violation unsplit data.
        rf_predict_call_expr: nodes.Expr = find_node(
            # type: ignore
            ast.body,
            is_included_filter=string_match("rf1.predict"),
        )
        expected_msg_1 = RegexMessageTest.from_node(msg_id_pattern=TRAIN_TEST_RULE_ID, node=rf_predict_call_expr.value)
        assert_adds_messages_from(got_msg, expected_msg_1)

    def test_rf_train_test_split_with_random_split(self):
        """
        Tests whether the train-test-split fault is not detected when the data is
        split, and the train data is used to evaluate.
        """
        script = load_data_based_script("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)

        got_msg = self.linter.release_messages()

        # Non-violation split data.
        rf_fit_call_expr: nodes.Expr = find_node(ast.body, string_match("rf2.fit"))
        expected_msg_2 = RegexMessageTest.from_node(
            msg_id_pattern=TRAIN_TEST_RULE_ID, node=rf_fit_call_expr.value
        )  # type: ignore
        assert_not_adds_messages_from(got_msg, expected_msg_2)

    def test_multi_split_rf(self):
        script = load_data_based_script("multi_fit_rf", ["numeric_uniform_dataset", "binary_labels"])
        ast = self.walk_script(script)
        got_msg = self.linter.release_messages()

        # pred_node = ast.body[16]
        rf_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("rf2.predict"))
        unexpected_msg = RegexMessageTest.from_node(msg_id_pattern=NONLEAKY_RULE_ID, node=rf_fit_call_expr.value)
        assert_not_adds_messages_from(got_msg, unexpected_msg)
