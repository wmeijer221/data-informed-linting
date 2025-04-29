"""Class which test ChainIndexingPandasChecker."""

import importlib
import pylint.testutils

import dille.config
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from dille.tests.resources.resource_management import load_data_based_script_as_ast_body
from dille.tests.util import visit_nodes


class TestSklearnStandardScaler(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)
        importlib.reload(dille.config)
        dille.config.initialize()

    def test_non_violation_column_names(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_standard_scaler", ["numeric_uniform_dataset"])
        visit_nodes(self.checker, body, max_idx=5)

        svc_call_node = body[6].value
        self.checker.visit_call(svc_call_node)
        assert len(self.checker.messages) == 0

    def test_violation_column_names(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_standard_scaler_different_cols", ["numeric_uniform_dataset"])
        visit_nodes(self.checker, body, max_idx=5)

        svc_call_node = body[6].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id="preserve-column-order-between-predict-and-transform",
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.checker.visit_call(svc_call_node)

        self.checker.visit_call(svc_call_node)
        assert len(self.checker.messages) == 1
