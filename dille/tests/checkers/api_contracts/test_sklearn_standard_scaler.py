"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

import dille
from dille.tests.util import visit_nodes
from dille.tests.resources.resource_management import load_data_based_script_as_ast_body


class TestTestDatasetRead(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = dille.plugin.DatasetApiConflict

    def setup_method(self):
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)

    def test_rule_prerequisite(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body(
            "simple_standard_scaler", ["numeric_uniform_dataset"])
        visit_nodes(self.checker, body, max_idx=6)

        svc_call_node = body[5].value
        # expected_msg_range = pylint.testutils.MessageTest(
        #     msg_id="data-has-equal-ranges",
        #     node=svc_call_node,
        #     line=svc_call_node.lineno,
        #     end_line=svc_call_node.end_lineno,
        #     col_offset=svc_call_node.col_offset,
        #     end_col_offset=svc_call_node.end_col_offset,
        # )
        # with self.assertAddsMessages(expected_msg_range):
        self.checker.visit_call(svc_call_node)
        self.checker.visit_call(body[6].value)
