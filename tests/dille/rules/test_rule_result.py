"""
Specifies how the result of a rule is reported (#154). A rule that returns a `bool` is reported at its call only. A rule
that returns a `RuleResult` is reported at its call and then at the result's related nodes. Every failure gets an id,
in the order in which the rules fail.
"""

from textwrap import dedent
from unittest.mock import patch

import astroid
import astroid.nodes as nodes

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule_result import RuleResult
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages_strict,
    assert_not_adds_messages_from,
)

FAILING_BOOL_RULE_ID = "TEST-RR-0001"
FAILING_RESULT_RULE_ID = "TEST-RR-0002"
FAILING_RELATING_RULE_ID = "TEST-RR-0003"
PASSING_RELATING_RULE_ID = "TEST-RR-0004"
FAILING_RELATING_LOOK_AHEAD_RULE_ID = "TEST-RR-0005"
FAILING_PREDICT_RULE_ID = "TEST-RR-0006"

FIT_ENDPOINT = "sklearn.ensemble.RandomForestClassifier.fit"
PREDICT_ENDPOINT = "sklearn.ensemble.RandomForestClassifier.predict"


def _constructor_of(context: RuleEvaluationContext) -> nodes.NodeNG:
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    return constructor


@rule(rule_id=FAILING_BOOL_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def fails_with_bool(context: RuleEvaluationContext) -> bool:
    # Fails at every `fit`, so it is reported at each, as rules that return a `bool` are.
    return False


@rule(rule_id=FAILING_RESULT_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def fails_with_result(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=False)
    return result


@rule(rule_id=FAILING_RELATING_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def fails_relating_the_constructor(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=False, related_nodes=(_constructor_of(context),))
    return result


@rule(rule_id=PASSING_RELATING_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def passes_relating_the_constructor(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=True, related_nodes=(_constructor_of(context),))
    return result


@rule(rule_id=FAILING_RELATING_LOOK_AHEAD_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"], requires_look_ahead=True)
def fails_relating_the_constructor_with_look_ahead(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=False, related_nodes=(_constructor_of(context),))
    return result


@rule(rule_id=FAILING_PREDICT_RULE_ID, api_endpoint=PREDICT_ENDPOINT, tags=["test"])
def fails_at_predict(context: RuleEvaluationContext) -> bool:
    # Fails at every `predict`, so the failures of different calls are numbered.
    return False


FIT_AND_PREDICT = dedent("""
    import sklearn.ensemble

    model = sklearn.ensemble.RandomForestClassifier()
    _fit = model.fit(X_train, y_train)
    _predictions = model.predict(X_test)
    """)


class TestRuleResult(DilleCheckerTestCase):
    """The basic cases: a failed result without related nodes is reported at its call only, like `False`."""

    RUN_SAFE = False
    TARGET_RULES = [FAILING_BOOL_RULE_ID, FAILING_RESULT_RULE_ID]
    TEST_RULES = [fails_with_bool, fails_with_result]

    def test_reports_a_failed_rule_without_related_nodes_at_its_call_only(self) -> None:
        ast = self.walk_script(FIT_AND_PREDICT)

        fit_call = find_node(ast.body, string_match("model.fit(")).value
        assert_adds_messages_strict(
            self,
            RegexMessageTest.from_node(FAILING_BOOL_RULE_ID, fit_call),
            RegexMessageTest.from_node(FAILING_RESULT_RULE_ID, fit_call),
        )


class TestRuleResultWithRelatedNodes(DilleCheckerTestCase):
    """
    Results that relate the constructor of the fitted model. A failed result is reported at its call, and then at its
    related nodes; so is one of a rule that requires look-ahead, after the module's other messages. A passed result is
    reported at none of them.
    """

    RUN_SAFE = False
    TARGET_RULES = [FAILING_RELATING_RULE_ID, PASSING_RELATING_RULE_ID, FAILING_RELATING_LOOK_AHEAD_RULE_ID]
    TEST_RULES = [
        fails_relating_the_constructor,
        passes_relating_the_constructor,
        fails_relating_the_constructor_with_look_ahead,
    ]

    def test_reports_a_failed_rule_at_its_call_and_then_at_its_related_nodes(self) -> None:
        ast = self.walk_script(FIT_AND_PREDICT)

        constructor = find_node(ast.body, string_match("RandomForestClassifier(")).value
        fit_call = find_node(ast.body, string_match("model.fit(")).value
        assert_adds_messages_strict(
            self,
            RegexMessageTest.from_node(FAILING_RELATING_RULE_ID, fit_call),
            RegexMessageTest.from_node(FAILING_RELATING_RULE_ID, constructor),
            RegexMessageTest.from_node(FAILING_RELATING_LOOK_AHEAD_RULE_ID, fit_call),
            RegexMessageTest.from_node(FAILING_RELATING_LOOK_AHEAD_RULE_ID, constructor),
        )

    def test_reports_a_passed_rule_at_none_of_its_related_nodes(self) -> None:
        ast = self.walk_script(FIT_AND_PREDICT)

        constructor = find_node(ast.body, string_match("RandomForestClassifier(")).value
        fit_call = find_node(ast.body, string_match("model.fit(")).value
        messages = self.linter.release_messages()
        # The rule returns a passed result that relates the constructor, so it is reported at neither node.
        assert_not_adds_messages_from(
            messages,
            RegexMessageTest.from_node(PASSING_RELATING_RULE_ID, fit_call),
            RegexMessageTest.from_node(PASSING_RELATING_RULE_ID, constructor),
        )


class TestRuleResultIds(DilleCheckerTestCase):
    """
    The ids of failures: the nth failure of the checker gets id n, whether its rule returns a `bool` or a result. A
    passed rule gets none, and a rule that requires look-ahead gets its id when it is evaluated, after the module.
    """

    RUN_SAFE = False
    TARGET_RULES = [
        FAILING_BOOL_RULE_ID,
        PASSING_RELATING_RULE_ID,
        FAILING_RELATING_LOOK_AHEAD_RULE_ID,
        FAILING_PREDICT_RULE_ID,
    ]
    TEST_RULES = [
        fails_with_bool,
        passes_relating_the_constructor,
        fails_relating_the_constructor_with_look_ahead,
        fails_at_predict,
    ]

    def test_numbers_failures_in_the_order_in_which_the_rules_fail(self) -> None:
        reported_ids = self._walk_and_collect_reported_ids(FIT_AND_PREDICT)

        # At the `fit`, the first rule fails, the second passes, and the third requires look-ahead, so it is stored. At
        # the `predict`, the fourth rule fails. The third rule fails after the module.
        assert reported_ids == [
            (FAILING_BOOL_RULE_ID, 1),
            (FAILING_PREDICT_RULE_ID, 2),
            (FAILING_RELATING_LOOK_AHEAD_RULE_ID, 3),
        ]

    def test_keeps_numbering_failures_across_modules(self) -> None:
        reported_ids = self._walk_and_collect_reported_ids(FIT_AND_PREDICT, FIT_AND_PREDICT)

        assert [failure_id for _, failure_id in reported_ids] == [1, 2, 3, 4, 5, 6]

    def _walk_and_collect_reported_ids(self, *sources: str) -> list[tuple[str, int | None]]:
        """Walks the sources with one checker, and returns the rule ID and the id of each reported failure, in order."""
        checker = self.checker
        with patch.object(checker, "_report_failed_rule", wraps=checker._report_failed_rule) as report_failed_rule:
            for source in sources:
                self.walk(astroid.parse(source), refresh_checker=False)
        reported_ids = [(call.args[1].id, call.args[2].id) for call in report_failed_rule.call_args_list]
        return reported_ids
