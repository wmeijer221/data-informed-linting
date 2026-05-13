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

from dille.ast_transformation.transform import MLCodeTransformer

IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")


class TestAstTransform(CheckerTestCaseWithArgs):
    """Class which tests AST transform."""

    CHECKER_CLASS = DatasetApiConflictChecker
    CHECKER_KWARGS = {"config": DatasetApiConflictCheckerConfig(write_transformed_ast_to_tmp_file=True)}

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        ast = load_data_based_script_as_ast("simple_rf_4", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        
        # Apply transformation pipeline
        transformer = MLCodeTransformer()
        ast = transformer._transform_module(ast)
        
        self.walk(ast)

        expected_msg = RegexMessageTest(msg_id_pattern=IMBALANCE_RULE_ID)
        assert_adds_messages(self, expected_msg, ignore_position=True)

    def test_complex_chain_rf(self):
        """Tests that complex chains (splitter + extractor) don't break the checker."""
        ast = load_data_based_script_as_ast("complex_chain_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        
        # Apply transformation pipeline
        transformer = MLCodeTransformer()
        ast = transformer._transform_module(ast)
        
        self.walk(ast)
        
        # Should still detect the imbalance
        expected_msg = RegexMessageTest(msg_id_pattern=IMBALANCE_RULE_ID)
        assert_adds_messages(self, expected_msg, ignore_position=True)

    def test_loop_unroll_rf(self):
        """Tests that loop unrolling works and allows the checker to see multiple fits."""
        ast = load_data_based_script_as_ast("loop_unroll_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        
        # Apply transformation pipeline
        transformer = MLCodeTransformer()
        ast = transformer._transform_module(ast)
        
        self.walk(ast)
        
        # Should still detect the imbalance (since it fits in the loop)
        expected_msg = RegexMessageTest(msg_id_pattern=IMBALANCE_RULE_ID)
        assert_adds_messages(self, expected_msg, ignore_position=True)

    def test_alias_expansion_rf(self):
        """Tests that import aliases are correctly expanded and don't break the checker."""
        ast = load_data_based_script_as_ast("alias_expansion_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        
        # Apply transformation pipeline
        transformer = MLCodeTransformer()
        ast = transformer._transform_module(ast)
        
        self.walk(ast)
        
        # Should detect the imbalance despite aliases
        expected_msg = RegexMessageTest(msg_id_pattern=IMBALANCE_RULE_ID)
        assert_adds_messages(self, expected_msg, ignore_position=True)
