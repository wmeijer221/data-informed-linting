"""Class which test ChainIndexingPandasChecker."""

import astroid.nodes as nodes

from tests.resources.resource_management import load_data_based_script
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages

RANGE_IS_EQUAL_RULE_ID = get_pattern_for_definition("Data Has Equal Ranges")
SCALE_IS_EQUAL_RULE_ID = get_pattern_for_definition("Data Has Equal Scales")
IMBALANCE_RULE_ID = get_pattern_for_definition("Target Classes Must Be Balanced")
FUNCTION_SHAPE_RULE_ID = get_pattern_for_definition("Decision Function Shape Configuration")


class TestSklearnSVC(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    RUN_SAFE = False

    def test_violate_svc_range_is_equal(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"])
        ast = self.walk_script(script)

        svc_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("svc.fit"))
        expected_msg_range = RegexMessageTest.from_node(
            msg_id_pattern=RANGE_IS_EQUAL_RULE_ID,
            node=svc_fit_call_expr.value,
        )
        expected_msg_scale = RegexMessageTest.from_node(
            msg_id_pattern=SCALE_IS_EQUAL_RULE_ID,
            node=svc_fit_call_expr.value,
        )
        assert_adds_messages(self, expected_msg_scale, expected_msg_range)

    def test_violate_svc_class_imbalance(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_svm", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        ast = self.walk_script(script)

        svc_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("svc.fit"))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=IMBALANCE_RULE_ID,
            node=svc_fit_call_expr.value,
        )
        assert_adds_messages(self, expected_msg)

    def test_svm_predict(self):
        script = load_data_based_script("simple_svm_predict", ["numeric_uniform_dataset", "multiclass_labels"])
        ast = self.walk_script(script)

        svc_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("svc.predict"))
        expected_msg = RegexMessageTest.from_node(
            msg_id_pattern=FUNCTION_SHAPE_RULE_ID,
            node=svc_fit_call_expr.value,
        )
        assert_adds_messages(self, expected_msg)
