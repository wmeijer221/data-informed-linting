"""Class which test ChainIndexingPandasChecker."""

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.better_checker_test_case import assert_adds_messages_strict, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition

COLUMN_RULE_ID = get_pattern_for_definition(
    "Preserve Column Order Between Calls")


class TestSklearnStandardScaler(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_non_violation_column_names(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_standard_scaler", [
                                            "numeric_uniform_dataset"])
        self.walk(ast)
        got = self.linter.release_messages()
        assert len(got) == 0

    def test_violation_column_names(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_standard_scaler_different_cols", [
                                            "numeric_uniform_dataset"])
        self.walk(ast)

        svc_call_node = ast.body[6].value
        expected_msg = RegexMessageTest(
            msg_id_pattern=COLUMN_RULE_ID,
            node=svc_call_node,
            line=svc_call_node.lineno,
            end_line=svc_call_node.end_lineno,
            col_offset=svc_call_node.col_offset,
            end_col_offset=svc_call_node.end_col_offset,
        )
        assert_adds_messages_strict(self, expected_msg)
