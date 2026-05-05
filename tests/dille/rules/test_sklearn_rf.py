"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.regex_message_test import (
    assert_adds_messages,
    assert_adds_messages_from,
    assert_not_adds_messages_with_pattern,
    assert_not_adds_messages_from,
    RegexMessageTest,
)
from tests.util.dille_output_definition_ids import get_pattern_for_definition

IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")

NONLEAKY_RULE_ID = get_pattern_for_definition("Non-leaky preprocessing")
TRAIN_TEST_RULE_ID = get_pattern_for_definition("Random training and validation data")


class TestSklearnRandomForest(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_non_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)
        assert_not_adds_messages_with_pattern(self, IMBALANCE_RULE_ID)

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        self.walk(ast)

        svc_call_node = ast.body[7].value
        expected_msg = RegexMessageTest(
            msg_id_pattern=IMBALANCE_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        assert_adds_messages(self, expected_msg)

    def test_identical_train_an_test_pipelines_is_correct(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_rf_3", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)
        assert_not_adds_messages_with_pattern(self, NONLEAKY_RULE_ID)  # type: ignore

    def test_identical_train_an_test_pipelines_is_incorrect(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_rf_2", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)
        violating_node = ast.body[13].value  # type: ignore
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=NONLEAKY_RULE_ID, node=violating_node)  # type: ignore
        assert_adds_messages(self, expected_msg)

    def test_rf_train_test_split_with_train_data(self):
        """Tests whether the train-test-split fault is detected when the data is not split."""

        ast = load_data_based_script_as_ast("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)

        got_msg = self.linter.release_messages()

        # Violation unsplit data.
        violating_node_2 = ast.body[15].value  # type: ignore
        expected_msg_3 = RegexMessageTest.from_node(
            msg_id_pattern=TRAIN_TEST_RULE_ID, node=violating_node_2
        )  # type: ignore
        assert_not_adds_messages_from(got_msg, expected_msg_3)

    def test_rf_train_test_split_no_random_split(self):
        """Tests whether the train-test-split fault is not detected when the data is split."""
        ast = load_data_based_script_as_ast("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)

        got_msg = self.linter.release_messages()

        # Violation unsplit data.
        violating_node_1 = ast.body[8].value  # type: ignore
        expected_msg_1 = RegexMessageTest.from_node(
            msg_id_pattern=TRAIN_TEST_RULE_ID, node=violating_node_1
        )  # type: ignore
        assert_adds_messages_from(got_msg, expected_msg_1)

    def test_rf_train_test_split_with_random_split(self):
        """
        Tests whether the train-test-split fault is not detected when the data is
        split, and the train data is used to evaluate.
        """
        ast = load_data_based_script_as_ast("simple_rf_train_test_split", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)

        got_msg = self.linter.release_messages()

        # Non-violation split data.
        non_violating_node = ast.body[12].value  # type: ignore
        expected_msg_2 = RegexMessageTest.from_node(
            msg_id_pattern=TRAIN_TEST_RULE_ID, node=non_violating_node
        )  # type: ignore
        assert_not_adds_messages_from(got_msg, expected_msg_2)

    def test_multi_split_rf(self):
        ast = load_data_based_script_as_ast("multi_fit_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)
        got_msg = self.linter.release_messages()

        pred_node = ast.body[16]
        unexpected_msg = RegexMessageTest.from_node(msg_id_pattern=NONLEAKY_RULE_ID, node=pred_node)
        assert_not_adds_messages_from(got_msg, unexpected_msg)
