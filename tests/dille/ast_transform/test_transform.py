"""Class which test ChainIndexingPandasChecker."""

import astroid.nodes as nodes
import astroid

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig

from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.resources.resource_management import load_data_based_script
from tests.util.regex_message_test import (
    assert_adds_messages,
    RegexMessageTest,
)
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.ast_node_finder import find_node, string_match

from dille.ast_transformation.transform import MLCodeTransformer

IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")


class TestAstTransform(DilleCheckerTestCase):
    """Class which tests AST transform."""

    CHECKER_KWARGS = {
        "config": DatasetApiConflictCheckerConfig(
            write_transformed_ast_to_tmp_file=True, load_depricated_guarantees=True, load_depricated_rules=True
        )
    }

    def setup_method(self):
        super().setup_method()
        self._ml_transformer = MLCodeTransformer()

    def test_violate_rf_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        source = load_data_based_script("simple_rf_4", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        source_ast = astroid.parse(source, "", None, apply_transforms=False)
        fit_call_expr = find_node(source_ast.body, is_included_filter=string_match("rf.fit(Xtrain, ytrain)"))
        assert isinstance(fit_call_expr, nodes.Expr)

        transformed_ast = astroid.parse(source, "", None, apply_transforms=True)
        self.walk(transformed_ast)

        expected_msg = RegexMessageTest.from_node(msg_id_pattern=IMBALANCE_RULE_ID, node=fit_call_expr.value)
        assert_adds_messages(self, expected_msg)

    def test_complex_chain_rf(self):
        """Tests that complex chains (splitter + extractor) don't break the checker."""
        source = load_data_based_script("complex_chain_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        source_ast = astroid.parse(source, "", None, apply_transforms=False)
        fit_call_chain = find_node(source_ast.body, is_included_filter=string_match(".fit(X, y)"))
        # This returns the whole line, so we'll have to do some chaining magic to get the right one.
        fit_call = fit_call_chain.value.func.expr  # type: ignore

        transformed_ast = astroid.parse(source, "", None, apply_transforms=True)
        self.walk(transformed_ast)

        # Should still detect the imbalance
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=IMBALANCE_RULE_ID, node=fit_call)
        assert_adds_messages(self, expected_msg)

    def test_loop_unroll_rf(self):
        """Tests that loop unrolling works and allows the checker to see multiple fits."""
        source = load_data_based_script("loop_unroll_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        source_ast = astroid.parse(source, "", None, apply_transforms=False)
        fit_call_expr: nodes.Expr = find_node(source_ast.body, is_included_filter=string_match("rf.fit(X, y)"))  # type: ignore

        transformed_ast = astroid.parse(source, "", None, apply_transforms=True)
        self.walk(transformed_ast)

        # Should still detect the imbalance (since it fits in the loop)
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=IMBALANCE_RULE_ID, node=fit_call_expr.value)
        assert_adds_messages(self, expected_msg)

    def test_alias_expansion_rf(self):
        """Tests that import aliases are correctly expanded and don't break the checker."""
        source = load_data_based_script("alias_expansion_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        source_ast = astroid.parse(source, "", None, apply_transforms=False)
        fit_call_expr: nodes.Expr = find_node(source_ast.body, is_included_filter=string_match("rf.fit"))  # type: ignore

        transformed_ast = astroid.parse(source, "", None, apply_transforms=True)
        self.walk(transformed_ast)

        # Should detect the imbalance despite aliases
        expected_msg = RegexMessageTest.from_node(msg_id_pattern=IMBALANCE_RULE_ID, node=fit_call_expr.value)
        assert_adds_messages(self, expected_msg)


# TODO: Solve the bug that this case tests.
#     def test_case_5(self):
#         source = """
# import go
# def test_func(x, y, z):
#     fig = go.Figure()
#     for i in range(f(y)):
#         fig.add_trace(go.test_function(X))
#         fig.update_layout(hoverlabel=dict(font=z))
#     fig.update_layout(font=z)
#     fig.show()
# test_func("test_var_a", "test_var_b", "test_var_c")
# """

#         transformed_ast = astroid.parse(source, "", None, apply_transforms=True)
#         transformed = transformed_ast.as_string()
#         pass
