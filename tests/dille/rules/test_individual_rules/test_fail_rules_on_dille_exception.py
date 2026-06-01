"""Class which test ChainIndexingPandasChecker."""

import astroid.nodes as nodes

from dille.base.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig

from tests.resources.resource_management import load_data_based_script
from tests.util.regex_message_test import assert_adds_messages_strict, RegexMessageTest
from tests.util.dille_output_definition_ids import get_pattern_for_definition
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.ast_node_finder import find_node, string_match

SPARSE_DATA_RULE_ID = get_pattern_for_definition("Sparse Data Is Incompatible With Centering")
DENSE_DATA_RULE_ID = get_pattern_for_definition("Dense Output Warning")


class TestFailRulesOnDilleException(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_KWARGS = {
        "config": DatasetApiConflictCheckerConfig(
            fail_rules_on_dille_exception=True, load_depricated_guarantees=True, load_depricated_rules=True
        )
    }

    def test_violation_unimplemented_rules(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        ast = self.walk_script(script)

        # NOTE: This test case is dependent on the two rules that look at densities not being implemented.
        ss_fit_call_expr: nodes.Expr = find_node(ast.body, is_included_filter=string_match("ss.fit"))
        expected_msg1 = RegexMessageTest.from_node(
            msg_id_pattern=SPARSE_DATA_RULE_ID,
            node=ss_fit_call_expr.value,
        )
        ss_transform_call_assign: nodes.Assign = find_node(ast.body, is_included_filter=string_match("ss.transform"))
        expected_msg2 = RegexMessageTest.from_node(
            msg_id_pattern=DENSE_DATA_RULE_ID,
            node=ss_transform_call_assign.value,
        )
        # TODO: don't ignore the position...
        # assert_adds_messages_strict(self, expected_msg1, expected_msg2)
        assert_adds_messages_strict(self, expected_msg1, expected_msg2)
