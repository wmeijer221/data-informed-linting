"""
Specifies how rules that declare `requires_look_ahead` are evaluated: after the whole module is traced, instead of at
the call that they are registered at, and reported at that call (#177).
"""

from textwrap import dedent

import astroid
import astroid.nodes as nodes
import pytest

from dille.rules.decorators import rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.invocation_counter import RULE_INVOCATION
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import (
    RegexMessageTest,
    assert_adds_messages_strict,
    assert_adds_messages_strict_from,
    assert_not_adds_messages_from,
)

LOOK_AHEAD_RULE_ID = "TEST-LA-0001"
BACKWARD_RULE_ID = "TEST-LA-0002"
CRASHING_RULE_ID = "TEST-LA-0003"
CRASHING_LOOK_AHEAD_RULE_ID = "TEST-LA-0004"

FIT_ENDPOINT = "sklearn.ensemble.RandomForestClassifier.fit"
PREDICT_ENDPOINT = "sklearn.ensemble.RandomForestClassifier.predict"


def _is_scored_after_fit(context: RuleEvaluationContext) -> bool:
    """Passes if the call tracer holds a `score` call on the fitted estimator below the `fit` call."""
    trace = context.state.call_tracer.get_trace(context.call_node)
    later_scores = [
        call
        for call in trace
        if isinstance(call, nodes.Call)
        and isinstance(call.func, nodes.Attribute)
        and call.func.attrname == "score"
        and call.lineno > context.call_node.lineno
    ]
    is_scored = len(later_scores) > 0
    return is_scored


@rule(rule_id=LOOK_AHEAD_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"], requires_look_ahead=True)
def is_scored_after_fit_with_look_ahead(context: RuleEvaluationContext) -> bool:
    """Evaluated after the module is traced, so it sees a `score` below the `fit`."""
    return _is_scored_after_fit(context)


@rule(rule_id=BACKWARD_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"])
def is_scored_after_fit_without_look_ahead(context: RuleEvaluationContext) -> bool:
    """Evaluated at the `fit`, before the code below it is traced, so it never sees a `score` below the `fit`."""
    return _is_scored_after_fit(context)


@rule(rule_id=CRASHING_RULE_ID, api_endpoint=PREDICT_ENDPOINT, tags=["test"])
def crashes_at_predict(context: RuleEvaluationContext) -> bool:
    raise RuntimeError("rule crashed")


@rule(rule_id=CRASHING_LOOK_AHEAD_RULE_ID, api_endpoint=FIT_ENDPOINT, tags=["test"], requires_look_ahead=True)
def crashes_with_look_ahead(context: RuleEvaluationContext) -> bool:
    raise RuntimeError("rule crashed")


FIT_WITHOUT_SCORE = dedent("""
    import sklearn.ensemble

    model = sklearn.ensemble.RandomForestClassifier()
    _fit = model.fit(X_train, y_train)
    """)


class TestDeferredRuleEvaluation(DilleCheckerTestCase):
    """
    The basic cases. Both rules check whether the model is scored below its `fit`. The rule with look-ahead is evaluated
    after the module is traced, so it passes when there is such a `score`. The rule without look-ahead is evaluated at
    the `fit`, before that `score` is traced, so it fails even then.
    """

    RUN_SAFE = False
    TARGET_RULES = [LOOK_AHEAD_RULE_ID, BACKWARD_RULE_ID]
    TEST_RULES = [is_scored_after_fit_with_look_ahead, is_scored_after_fit_without_look_ahead]

    def test_evaluates_look_ahead_rule_with_the_calls_below_its_call(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier()
            _fit = model.fit(X_train, y_train)
            _score = model.score(X_test, y_test)
            """)

        ast = self.walk_script(source)

        fit_call = find_node(ast.body, string_match("model.fit(")).value
        messages = self.linter.release_messages()
        # The rule with look-ahead returns `True`: it sees the `score` below the `fit`, so it isn't reported.
        assert_not_adds_messages_from(messages, RegexMessageTest.from_node(LOOK_AHEAD_RULE_ID, fit_call))
        # The rule without look-ahead returns `False`: the `score` isn't traced yet when it is evaluated at the `fit`, so
        # it is reported, although the model is scored.
        assert_adds_messages_strict_from(messages, RegexMessageTest.from_node(BACKWARD_RULE_ID, fit_call))

    def test_reports_look_ahead_rules_at_their_calls_after_the_other_messages(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            first = sklearn.ensemble.RandomForestClassifier()
            _first_fit = first.fit(X_train, y_train)
            second = sklearn.ensemble.RandomForestClassifier()
            _second_fit = second.fit(X_train, y_train)
            _second_score = second.score(X_test, y_test)
            third = sklearn.ensemble.RandomForestClassifier()
            _third_fit = third.fit(X_train, y_train)
            """)

        ast = self.walk_script(source)

        first_fit = find_node(ast.body, string_match("first.fit(")).value
        second_fit = find_node(ast.body, string_match("second.fit(")).value
        third_fit = find_node(ast.body, string_match("third.fit(")).value
        messages = self.linter.release_messages()
        # The rule with look-ahead returns `True` at the `fit` of the second model, which is scored below it.
        assert_not_adds_messages_from(messages, RegexMessageTest.from_node(LOOK_AHEAD_RULE_ID, second_fit))
        # The rule without look-ahead returns `False` at every `fit`. The rule with look-ahead returns `False` at the
        # `fit` of the first and third model, which are never scored. It is evaluated when the module is left, so its
        # messages come last, in the order of their calls.
        assert_adds_messages_strict_from(
            messages,
            RegexMessageTest.from_node(BACKWARD_RULE_ID, first_fit),
            RegexMessageTest.from_node(BACKWARD_RULE_ID, second_fit),
            RegexMessageTest.from_node(BACKWARD_RULE_ID, third_fit),
            RegexMessageTest.from_node(LOOK_AHEAD_RULE_ID, first_fit),
            RegexMessageTest.from_node(LOOK_AHEAD_RULE_ID, third_fit),
        )


class TestDeferredRuleStorage(DilleCheckerTestCase):
    """
    The evaluator stores the rules with look-ahead until the module is left, and doesn't keep them afterwards: they are
    cleared once they are evaluated, and when the next module is entered after a walk that failed halfway.
    """

    RUN_SAFE = False
    TARGET_RULES = [LOOK_AHEAD_RULE_ID, CRASHING_RULE_ID]
    TEST_RULES = [is_scored_after_fit_with_look_ahead, crashes_at_predict]

    def test_clears_look_ahead_rules_once_evaluated(self) -> None:
        self.walk(astroid.parse(FIT_WITHOUT_SCORE))

        assert self.checker._rule_evaluator._deferred_contexts == list()

    def test_clears_look_ahead_rules_of_a_failed_walk_when_entering_the_next_module(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier()
            _fit = model.fit(X_train, y_train)
            _predictions = model.predict(X_test)
            """)
        ast = astroid.parse(source)
        with pytest.raises(RuntimeError, match="rule crashed"):
            self.walk(ast)
        fit_call = find_node(ast.body, string_match("model.fit(")).value
        rule_evaluator = self.checker._rule_evaluator
        # The walk failed at the `predict`, so the module is never left, and the rule of its `fit` is still stored.
        assert [context.call_node for context in rule_evaluator._deferred_contexts] == [fit_call]

        self.checker.visit_module(astroid.parse("import sklearn.ensemble\n"))

        assert rule_evaluator._deferred_contexts == list()


class TestDeferredRuleEvaluationInSafeMode(DilleCheckerTestCase):
    """Rules with look-ahead are evaluated in safe mode and counted like the other rules."""

    RUN_SAFE = True
    TARGET_RULES = [CRASHING_LOOK_AHEAD_RULE_ID, LOOK_AHEAD_RULE_ID]
    # The crashing rule comes first, so the other rule is evaluated after the crash.
    TEST_RULES = [crashes_with_look_ahead, is_scored_after_fit_with_look_ahead]

    def test_evaluates_the_other_look_ahead_rules_after_one_crashes(self) -> None:
        ast = self.walk_script(FIT_WITHOUT_SCORE)

        fit_call = find_node(ast.body, string_match("model.fit(")).value
        assert_adds_messages_strict(self, RegexMessageTest.from_node(LOOK_AHEAD_RULE_ID, fit_call))
        counts = self.checker.state.invocation_counter.to_dict()
        assert counts == {
            RULE_INVOCATION: {
                CRASHING_LOOK_AHEAD_RULE_ID: dict(failed_with_error=1, no_error=0),
                LOOK_AHEAD_RULE_ID: dict(failed_with_error=0, no_error=1),
            }
        }
