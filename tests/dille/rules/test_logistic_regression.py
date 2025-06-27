import astroid
import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.better_checker_test_case import assert_adds_messages, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition

NO_HIGH_CORRELATION_NAME = get_pattern_for_definition("No High Correlation")


class TestSklearnLogisticRegression(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_violate_high_correlation(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast(
            "simple_logit", ["spearman_correlated_data"])
        self.walk(ast)

        fit_node: astroid.Call = ast.body[9].value
        expected_msg_corr = RegexMessageTest(
            msg_id_pattern=NO_HIGH_CORRELATION_NAME,
            node=fit_node,
            line=fit_node.lineno,
            end_line=fit_node.end_lineno,
            col_offset=fit_node.col_offset,
            end_col_offset=fit_node.end_col_offset,
        )
        assert_adds_messages(self, expected_msg_corr)
