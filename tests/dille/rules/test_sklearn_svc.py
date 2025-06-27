"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.better_checker_test_case import assert_adds_messages, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition

RANGE_IS_EQUAL_RULE_ID = get_pattern_for_definition("Data Has Equal Ranges")
SCALE_IS_EQUAL_RULE_ID = get_pattern_for_definition("Data Has Equal Scales")
IMBALANCE_RULE_ID = get_pattern_for_definition(
    "Target Classes Must Be Balanced")
FUNCTION_SHAPE_RULE_ID = get_pattern_for_definition(
    "Decision Function Shape Configuration")


class TestSklearnSVC(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_violate_svc_range_is_equal(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast(
            "simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"])
        self.walk(ast)

        svc_call_node = ast.body[7].value
        expected_msg_range = RegexMessageTest(
            msg_id_pattern=RANGE_IS_EQUAL_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        expected_msg_scale = RegexMessageTest(
            msg_id_pattern=SCALE_IS_EQUAL_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        assert_adds_messages(self, expected_msg_scale, expected_msg_range)

    def test_violate_svc_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast(
            "simple_svm", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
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

    def test_svm_predict(self):
        ast = load_data_based_script_as_ast(
            "simple_svm_predict", ["numeric_uniform_dataset", "multiclass_labels"])
        self.walk(ast)

        svc_call_node = ast.body[8].value
        expected_msg = RegexMessageTest(
            msg_id_pattern=FUNCTION_SHAPE_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        assert_adds_messages(self, expected_msg)
