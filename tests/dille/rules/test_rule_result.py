"""
Specifies how the result of a rule is reported (#154). A rule that returns a `bool`, or a `RuleResult` that names no
related nodes, is reported at the call that it is evaluated at. A rule that returns a `RuleResult` with related nodes is
reported at those nodes, in order. The evaluator returns each failure as a `RuleFailure`, which holds the rule's result
with the rule and its call, numbered in the order in which the rules fail.
"""

from textwrap import dedent
from unittest.mock import patch

import astroid
import astroid.nodes as nodes
import pytest

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext, RuleFailure
from dille.rules.rule_result import UNSPECIFIED_INVOLVEMENT, RuleResult
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages_strict,
    assert_adds_messages_strict_from,
    assert_not_adds_messages_from,
)

FAILING_BOOL_RULE_ID = "TEST-RR-0001"
FAILING_RESULT_RULE_ID = "TEST-RR-0002"
FAILING_RELATING_RULE_ID = "TEST-RR-0003"
PASSING_RELATING_RULE_ID = "TEST-RR-0004"
FAILING_RELATING_LOOK_AHEAD_RULE_ID = "TEST-RR-0005"
FAILING_PREDICT_RULE_ID = "TEST-RR-0006"
FAILING_CAUSE_ONLY_RULE_ID = "TEST-RR-0007"
PASSING_BOOL_RULE_ID = "TEST-RR-0008"
PASSING_RESULT_RULE_ID = "TEST-RR-0009"

FIT_ENDPOINT = "sklearn.ensemble.RandomForestClassifier.fit"
PREDICT_ENDPOINT = "sklearn.ensemble.RandomForestClassifier.predict"

DETECTED_INVOLVEMENT = "detected"
CAUSE_INVOLVEMENT = "cause"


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


@rule(rule_id=PASSING_BOOL_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def passes_with_bool(context: RuleEvaluationContext) -> bool:
    # Passes at every `fit`, so it is never reported.
    return True


@rule(rule_id=PASSING_RESULT_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def passes_with_result(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=True)
    return result


@rule(rule_id=FAILING_RELATING_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def fails_relating_the_call_and_the_constructor(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(
        passed=False,
        related_nodes=(context.call_node, _constructor_of(context)),
        involvements=(DETECTED_INVOLVEMENT, CAUSE_INVOLVEMENT),
    )
    return result


@rule(rule_id=PASSING_RELATING_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def passes_relating_the_constructor(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=True, related_nodes=(_constructor_of(context),))
    return result


@rule(rule_id=FAILING_CAUSE_ONLY_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def fails_relating_only_the_constructor(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=False, related_nodes=(_constructor_of(context),))
    return result


@rule(rule_id=FAILING_RELATING_LOOK_AHEAD_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"], requires_look_ahead=True)
def fails_relating_the_call_and_the_constructor_with_look_ahead(context: RuleEvaluationContext) -> RuleResult:
    result = RuleResult(passed=False, related_nodes=(context.call_node, _constructor_of(context)))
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


def _walk_and_collect_failures(test_case: DilleCheckerTestCase, *modules: nodes.Module) -> list[RuleFailure]:
    """Walks the modules with the test case's checker, and returns the failures that it reports, in order."""
    checker = test_case.checker
    with patch.object(checker, "_report_failed_rule", wraps=checker._report_failed_rule) as report_failed_rule:
        for module in modules:
            test_case.walk(module, refresh_checker=False)
    failures = [call.args[0] for call in report_failed_rule.call_args_list]
    return failures


class TestRuleResult(DilleCheckerTestCase):
    """
    The basic cases: rules that return a `bool`, and rules that return a result that names no related nodes. A passed one
    isn't reported. A failed one keeps naming no related nodes, and the checker falls back to reporting it at its call.
    """

    RUN_SAFE = False
    TARGET_RULES = [PASSING_BOOL_RULE_ID, PASSING_RESULT_RULE_ID, FAILING_BOOL_RULE_ID, FAILING_RESULT_RULE_ID]
    TEST_RULES = [passes_with_bool, passes_with_result, fails_with_bool, fails_with_result]

    def test_allows_a_passed_rule_that_names_no_related_nodes(self) -> None:
        ast = self.walk_script(FIT_AND_PREDICT)

        fit_call = find_node(ast.body, string_match("model.fit(")).value
        messages = self.linter.release_messages()
        # One rule returns `True`, and the other a passed result, so neither is reported at the call.
        assert_not_adds_messages_from(
            messages,
            RegexMessageTest.from_node(PASSING_BOOL_RULE_ID, fit_call),
            RegexMessageTest.from_node(PASSING_RESULT_RULE_ID, fit_call),
        )

    def test_reports_a_failed_rule_that_names_no_related_nodes_at_its_call(self) -> None:
        ast = self.walk_script(FIT_AND_PREDICT)

        fit_call = find_node(ast.body, string_match("model.fit(")).value
        # The passing rules add no messages.
        assert_adds_messages_strict(
            self,
            RegexMessageTest.from_node(FAILING_BOOL_RULE_ID, fit_call),
            RegexMessageTest.from_node(FAILING_RESULT_RULE_ID, fit_call),
        )

    def test_records_the_rule_and_its_call_with_the_result(self) -> None:
        module = astroid.parse(FIT_AND_PREDICT)

        failures = _walk_and_collect_failures(self, module)

        fit_call = find_node(module.body, string_match("model.fit(")).value
        recorded = [(failure.rule.id, failure.evaluated_node, failure.result.related_nodes) for failure in failures]
        # The passing rules have no failure. The evaluator doesn't add the call to the related nodes of the others; the
        # checker reports at it because there are none.
        assert recorded == [
            (FAILING_BOOL_RULE_ID, fit_call, tuple()),
            (FAILING_RESULT_RULE_ID, fit_call, tuple()),
        ]


class TestRuleResultWithRelatedNodes(DilleCheckerTestCase):
    """
    Results that name related nodes: the call and the constructor of the fitted model, or only the constructor. A failed
    result is reported at exactly those nodes, also for a rule that requires look-ahead, after the module's other
    messages. A passed result is reported at none of them.
    """

    RUN_SAFE = False
    TARGET_RULES = [
        FAILING_RELATING_RULE_ID,
        PASSING_RELATING_RULE_ID,
        FAILING_CAUSE_ONLY_RULE_ID,
        FAILING_RELATING_LOOK_AHEAD_RULE_ID,
    ]
    TEST_RULES = [
        fails_relating_the_call_and_the_constructor,
        passes_relating_the_constructor,
        fails_relating_only_the_constructor,
        fails_relating_the_call_and_the_constructor_with_look_ahead,
    ]

    def test_allows_a_passed_rule_that_names_related_nodes(self) -> None:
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

    def test_reports_a_failed_rule_at_each_of_its_related_nodes_in_order(self) -> None:
        ast = self.walk_script(FIT_AND_PREDICT)

        constructor = find_node(ast.body, string_match("RandomForestClassifier(")).value
        fit_call = find_node(ast.body, string_match("model.fit(")).value
        messages = self.linter.release_messages()
        # The rule that relates only the constructor isn't reported at the call that it is evaluated at.
        assert_not_adds_messages_from(messages, RegexMessageTest.from_node(FAILING_CAUSE_ONLY_RULE_ID, fit_call))
        assert_adds_messages_strict_from(
            messages,
            RegexMessageTest.from_node(FAILING_RELATING_RULE_ID, fit_call),
            RegexMessageTest.from_node(FAILING_RELATING_RULE_ID, constructor),
            RegexMessageTest.from_node(FAILING_CAUSE_ONLY_RULE_ID, constructor),
            RegexMessageTest.from_node(FAILING_RELATING_LOOK_AHEAD_RULE_ID, fit_call),
            RegexMessageTest.from_node(FAILING_RELATING_LOOK_AHEAD_RULE_ID, constructor),
        )

    def test_keeps_the_related_nodes_and_involvements_that_the_rule_names(self) -> None:
        module = astroid.parse(FIT_AND_PREDICT)

        failures = _walk_and_collect_failures(self, module)

        constructor = find_node(module.body, string_match("RandomForestClassifier(")).value
        fit_call = find_node(module.body, string_match("model.fit(")).value
        recorded = [
            (failure.rule.id, failure.evaluated_node, failure.result.related_nodes_with_involvements()) for failure in failures
        ]
        assert recorded == [
            (FAILING_RELATING_RULE_ID, fit_call, ((fit_call, DETECTED_INVOLVEMENT), (constructor, CAUSE_INVOLVEMENT))),
            (FAILING_CAUSE_ONLY_RULE_ID, fit_call, ((constructor, UNSPECIFIED_INVOLVEMENT),)),
            (
                FAILING_RELATING_LOOK_AHEAD_RULE_ID,
                fit_call,
                ((fit_call, UNSPECIFIED_INVOLVEMENT), (constructor, UNSPECIFIED_INVOLVEMENT)),
            ),
        ]


class TestRuleResultInvolvements:
    """
    The involvements of related nodes: a result names either one for each related node, or none, which leaves each
    unspecified.
    """

    def test_pairs_each_related_node_with_its_involvement(self) -> None:
        module = astroid.parse(FIT_AND_PREDICT)
        constructor = find_node(module.body, string_match("RandomForestClassifier(")).value
        fit_call = find_node(module.body, string_match("model.fit(")).value
        cases = [
            (tuple(), tuple(), tuple()),
            ((fit_call,), tuple(), ((fit_call, UNSPECIFIED_INVOLVEMENT),)),
            (
                (fit_call, constructor),
                tuple(),
                ((fit_call, UNSPECIFIED_INVOLVEMENT), (constructor, UNSPECIFIED_INVOLVEMENT)),
            ),
            (
                (fit_call, constructor),
                (DETECTED_INVOLVEMENT, CAUSE_INVOLVEMENT),
                ((fit_call, DETECTED_INVOLVEMENT), (constructor, CAUSE_INVOLVEMENT)),
            ),
        ]
        for related_nodes, involvements, expected in cases:
            result = RuleResult(passed=False, related_nodes=related_nodes, involvements=involvements)

            assert result.related_nodes_with_involvements() == expected

    def test_rejects_involvements_that_do_not_match_the_related_nodes(self) -> None:
        module = astroid.parse(FIT_AND_PREDICT)
        constructor = find_node(module.body, string_match("RandomForestClassifier(")).value
        fit_call = find_node(module.body, string_match("model.fit(")).value
        cases = [
            (tuple(), (CAUSE_INVOLVEMENT,)),
            ((fit_call, constructor), (CAUSE_INVOLVEMENT,)),
            ((constructor,), (DETECTED_INVOLVEMENT, CAUSE_INVOLVEMENT)),
        ]
        for related_nodes, involvements in cases:
            with pytest.raises(ValueError, match="Expected one involvement for each"):
                RuleResult(passed=False, related_nodes=related_nodes, involvements=involvements)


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
        fails_relating_the_call_and_the_constructor_with_look_ahead,
        fails_at_predict,
    ]

    def test_numbers_failures_in_the_order_in_which_the_rules_fail(self) -> None:
        failures = _walk_and_collect_failures(self, astroid.parse(FIT_AND_PREDICT))

        # At the `fit`, the first rule fails, the second passes, and the third requires look-ahead, so it is stored. At
        # the `predict`, the fourth rule fails. The third rule fails after the module.
        assert [(failure.rule.id, failure.id) for failure in failures] == [
            (FAILING_BOOL_RULE_ID, 1),
            (FAILING_PREDICT_RULE_ID, 2),
            (FAILING_RELATING_LOOK_AHEAD_RULE_ID, 3),
        ]

    def test_keeps_numbering_failures_across_modules(self) -> None:
        failures = _walk_and_collect_failures(self, astroid.parse(FIT_AND_PREDICT), astroid.parse(FIT_AND_PREDICT))

        assert [failure.id for failure in failures] == [1, 2, 3, 4, 5, 6]
