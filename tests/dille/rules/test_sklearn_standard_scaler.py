"""Class which test ChainIndexingPandasChecker."""

import astroid.nodes as nodes
from pylint.testutils import CheckerTestCase

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.regex_message_test import assert_adds_messages_strict, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.ast_node_finder import find_node, string_match

COLUMN_RULE_ID = get_pattern_for_definition(
    "Preserve Column Order Between Calls")


class TestSklearnStandardScaler(CheckerTestCase):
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

        svc_fit_node_expr: nodes.Expr = find_node(
            ast.body, is_included_filter=string_match('ss.transform'))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=COLUMN_RULE_ID,
            node=svc_fit_node_expr.value,
        )
        assert_adds_messages_strict(self, expected_msg)
