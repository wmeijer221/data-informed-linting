"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.regex_message_test import (
    assert_adds_messages,
    assert_not_adds_messages_with_pattern,
    RegexMessageTest,
)
from tests.util.dille_output_definition_ids import get_pattern_for_definition

IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")

NONLEAKY_RULE_ID = get_pattern_for_definition("Non-leaky preprocessing")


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
