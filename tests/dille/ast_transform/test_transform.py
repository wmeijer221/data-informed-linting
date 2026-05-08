"""Class which test ChainIndexingPandasChecker."""

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig

from tests.util.checker_test_case_with_args import CheckerTestCaseWithArgs
from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.regex_message_test import (
    assert_adds_messages,
    RegexMessageTest,
)
from tests.util.dille_output_definition_ids import get_pattern_for_definition

IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")


class TestAstTransform(CheckerTestCaseWithArgs):
    """Class which tests AST transform."""

    CHECKER_CLASS = DatasetApiConflictChecker
    CHECKER_KWARGS = {"config": DatasetApiConflictCheckerConfig(write_transformed_ast_to_tmp_file=True)}

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_rf_4", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        self.walk(ast)

        expected_msg = RegexMessageTest(msg_id_pattern=IMBALANCE_RULE_ID)
        assert_adds_messages(self, expected_msg, ignore_position=True)

        # assert_adds_messages(self, expected_msg)
