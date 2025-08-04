"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker, DatasetApiConflictCheckerConfig

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.regex_message_test import assert_adds_messages_strict, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.checker_test_case_with_args import CheckerTestCaseWithArgs

RULE_ID_1 = get_pattern_for_definition("Sparse Data Is Incompatible With Centering")
RULE_ID_2 = get_pattern_for_definition("Dense Output Warning")


class TestSklearnStandardScaler(CheckerTestCaseWithArgs):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker
    CHECKER_KWARGS = {"config": DatasetApiConflictCheckerConfig(fail_rules_on_dille_exception=True)}

    def test_violation_unimplemented_rules(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_standard_scaler", ["numeric_uniform_dataset"])
        self.walk(ast)

        # NOTE: This test case is dependent on the two rules that look at densities not being implemented.
        svc_call_node = ast.body[5].value
        expected_msg1 = RegexMessageTest(
            msg_id_pattern=RULE_ID_1,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        svc_call_node = ast.body[6].value
        expected_msg2 = RegexMessageTest(
            msg_id_pattern=RULE_ID_2,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        assert_adds_messages_strict(self, expected_msg1, expected_msg2)
