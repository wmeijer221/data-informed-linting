import astroid.nodes as nodes
from pylint.testutils import CheckerTestCase

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.regex_message_test import assert_adds_messages, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.ast_node_finder import find_node, string_match

NO_HIGH_CORRELATION_NAME = get_pattern_for_definition("No High Correlation")


class TestSklearnLogisticRegression(CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_violate_high_correlation(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast(
            "simple_logit", ["spearman_correlated_data"])
        self.walk(ast)

        lr_fit_call_expr: nodes.Expr = find_node(
            ast.body, is_included_filter=string_match('model.fit'))
        expected_msg_corr = RegexMessageTest.from_node(
            msg_id_pattern=NO_HIGH_CORRELATION_NAME,
            node=lr_fit_call_expr.value,
        )
        assert_adds_messages(self, expected_msg_corr)
