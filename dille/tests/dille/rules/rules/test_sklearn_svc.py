"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from dille.tests.resources.resource_management import load_data_based_script_as_ast_body
from dille.tests.util import visit_nodes

RANGE_IS_EQUAL_RULE_ID = "dille-sksvf007-data-has-equal-ranges"
SCALE_IS_EQUAL_RULE_ID = "dille-sksvf002-data-has-equal-scales"
IMBALANCE_RULE_ID = "dille-sksvf001-target-classes-must-be-balanced"
FUNCTION_SHAPE_RULE_ID = "dille-sksvp003-decision-function-shape-configuration"


class TestSklearnSVC(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_violate_svc_range_is_equal(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"])
        visit_nodes(self.checker, body, max_idx=6)

        svc_call_node = body[7].value
        expected_msg_range = pylint.testutils.MessageTest(
            msg_id=RANGE_IS_EQUAL_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        expected_msg_scale = pylint.testutils.MessageTest(
            msg_id=SCALE_IS_EQUAL_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg_scale, expected_msg_range):
            self.checker.visit_call(svc_call_node)

    def test_violate_svc_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        body = load_data_based_script_as_ast_body("simple_svm", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        visit_nodes(self.checker, body, max_idx=6)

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

    def test_svm_predict(self):
        body = load_data_based_script_as_ast_body(
            "simple_svm_predict", ["numeric_uniform_dataset", "multiclass_labels"]
        )
        visit_nodes(self.checker, body, max_idx=7)

        svc_call_node = body[8].value
        expected_msg = pylint.testutils.MessageTest(
            msg_id=FUNCTION_SHAPE_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        with self.assertAddsMessages(expected_msg):
            self.checker.visit_call(svc_call_node)
