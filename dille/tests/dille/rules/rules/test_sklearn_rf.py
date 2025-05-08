"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from dille.tests.resources.resource_management import load_data_based_script_as_ast_body
from dille.tests.util import run_all_assignments


IMBALANCE_RULE_ID = "dille-skrff004-target-classes-must-be-balanced"


class TestSklearnRandomForest(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_non_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_rf", ["numeric_uniform_dataset", "binary_labels"])
        run_all_assignments(self.checker, body)

        svc_call_node = body[7].value
        self.checker.visit_call(svc_call_node)

        received_messages = self.checker.linter.release_messages()
        assert all(IMBALANCE_RULE_ID not in message.description for message in received_messages)

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        run_all_assignments(self.checker, body)

        svc_call_node = body[7].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id=IMBALANCE_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.checker.visit_call(svc_call_node)
