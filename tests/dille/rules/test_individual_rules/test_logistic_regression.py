import astroid.nodes as nodes

from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.resources.resource_management import load_data_based_script
from tests.util.regex_message_test import assert_adds_messages, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.ast_node_finder import find_node, string_match

NO_HIGH_CORRELATION_NAME = get_pattern_for_definition("No High Correlation")


class TestSklearnLogisticRegression(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    def test_violate_high_correlation(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_logit", ["spearman_correlated_data"])
        ast = self.walk_script(script)

        lr_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("model.fit"))
        expected_msg_corr = RegexMessageTest.from_node(
            msg_id_pattern=NO_HIGH_CORRELATION_NAME,
            node=lr_fit_call_expr.value,
        )
        # assert_adds_messages(self, expected_msg_corr)
        assert_adds_messages(self, expected_msg_corr, ignore_position=True)
