import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import astroid.nodes as nodes

from dille.base.checker_state import CheckerState
from dille.exceptions.safe import safe
from dille.rules.rule import Rule
from dille.rules.rule_result import RuleResult
from dille.util.invocation_counter import RULE_INVOCATION

logger = logging.getLogger(__name__)

_EvalMethod: TypeAlias = "Callable[[RuleEvaluationContext], bool | RuleResult]"


@dataclass
class RuleEvaluationContext:
    state: CheckerState
    call_node: nodes.Call
    rule: Rule


@dataclass(kw_only=True, frozen=True)
class RuleFailure:
    """A rule that failed at a call: the result that the rule returned, with what only the evaluator knows."""

    # Identifies the failure among all failures that the evaluator found, so the messages that report it can be traced
    # to each other: the nth failure gets id n.
    id: int
    rule: Rule
    # The call that the rule was evaluated at; for a rule that requires look-ahead, the call it was registered at.
    evaluated_node: nodes.Call
    # The result that the rule returned, or for a rule that returns a `bool`, a result without related nodes.
    result: RuleResult


class RuleEvaluator:
    def __init__(self, state: CheckerState):
        self._state = state
        # The contexts of the rules that require look-ahead, in the order in which their calls were visited.
        self._deferred_contexts: list[RuleEvaluationContext] = list()
        # The number of failed rules so far, of every call and module, so the nth failure gets id n.
        self._failure_count = 0

    def evaluate_rules_for_call(self, call_node: nodes.Call) -> Sequence[RuleFailure]:
        """
        Identifies the rules for a call, evaluates them, and returns the failures.

        A rule that requires look-ahead isn't evaluated here: its context is stored until `evaluate_deferred_rules`.
        """
        func_id = self._state.call_name_resolver.resolve(call_node)
        if func_id is None:
            return list()

        rules = self._state.rule_registry.for_endpoint(func_id)
        if len(rules) == 0:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            func_id = self._state.call_name_resolver.resolve(call_node)
            return list()

        logger.info(f"Evaluating contract for '{func_id}'")
        # The rules that require look-ahead need the code below this call, which isn't traced yet, so they are only stored.
        look_ahead_rules = [rule for rule in rules if rule.requires_look_ahead]
        for rule in look_ahead_rules:
            deferred_context = RuleEvaluationContext(self._state, call_node, rule)
            self._deferred_contexts.append(deferred_context)

        rules_to_evaluate = [rule for rule in rules if not rule.requires_look_ahead]
        failures = list()
        for rule in rules_to_evaluate:
            context = RuleEvaluationContext(self._state, call_node, rule)
            failure = self._evaluate_rule(context)
            if failure is not None:
                failures.append(failure)
        if len(failures) > 0:
            str_rules = ", ".join(f"{failure.rule.name} ({failure.rule.id})" for failure in failures)
            logger.info(f'Call to "{func_id}" violated {len(failures)} rules: {str_rules}')
        return failures

    def evaluate_deferred_rules(self) -> Sequence[RuleFailure]:
        """
        Evaluates the rules that require look-ahead, which `evaluate_rules_for_call` stored, and clears them.
        Returns the failures, whose evaluated node is the call that the rule was registered at.

        Call this once the whole module is traced, so the rules can see the calls below their own.
        """
        # The stored contexts are cleared before they are evaluated, so a second call doesn't evaluate and report them
        # again, and a rule that raises doesn't leave them behind.
        deferred_contexts = self._deferred_contexts
        self._deferred_contexts = list()
        failures = list()
        for context in deferred_contexts:
            failure = self._evaluate_rule(context)
            if failure is not None:
                failures.append(failure)
        if len(failures) > 0:
            str_rules = ", ".join(f"{failure.rule.name} ({failure.rule.id})" for failure in failures)
            logger.info(f"Deferred evaluation violated {len(failures)} rules: {str_rules}")
        return failures

    def clear_deferred_rules(self) -> None:
        """Drops the stored rules that require look-ahead without evaluating them."""
        if len(self._deferred_contexts) > 0:
            logger.warning(f"Dropping {len(self._deferred_contexts)} deferred rule evaluations without evaluating them.")
        self._deferred_contexts = list()

    def _evaluate_rule(self, context: RuleEvaluationContext) -> RuleFailure | None:
        """Evaluates the rule, and returns its failure, which gets the next id."""
        result = self._run_eval_method(context.rule.evaluator, context)
        if result is None or result.passed:
            # The rule passed, or raised in safe mode, so it has no failure to report.
            return None
        self._failure_count += 1
        failure = RuleFailure(id=self._failure_count, rule=context.rule, evaluated_node=context.call_node, result=result)
        return failure

    @safe
    def _run_eval_method(self, eval_method: _EvalMethod, context: RuleEvaluationContext) -> RuleResult:
        invocation_counter = self._state.invocation_counter
        try:
            outcome = eval_method(context)
        except Exception:
            invocation_counter.count(RULE_INVOCATION, context.rule.id, failed_with_error=True)
            raise
        invocation_counter.count(RULE_INVOCATION, context.rule.id, failed_with_error=False)
        result = _to_rule_result(outcome)
        return result


def _to_rule_result(outcome: bool | RuleResult) -> RuleResult:
    """Returns the rule's result, or for a rule that returns a `bool`, a result without related nodes."""
    if isinstance(outcome, RuleResult):
        return outcome
    # A rule may return a value that only acts as a `bool`, such as a NumPy boolean, so its truth value is used.
    result = RuleResult(passed=bool(outcome))
    return result
