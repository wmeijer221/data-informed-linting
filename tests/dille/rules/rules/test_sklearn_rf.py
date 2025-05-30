"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.better_checker_test_case import BetterCheckerTestCase


IMBALANCE_RULE_ID = "dille-skrff004-target-classes-must-be-balanced"


class TestSklearnRandomForest(pylint.testutils.CheckerTestCase, BetterCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_non_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast(
            "simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        self.walk(ast)
        self.assertNotAddsMessagesWithID(IMBALANCE_RULE_ID)

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast(
            "simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])

        svc_call_node = ast.body[7].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id=IMBALANCE_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.walk(ast)
