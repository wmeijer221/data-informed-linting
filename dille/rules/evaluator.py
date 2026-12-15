import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

import astroid.nodes as nodes

from dille.base.checker_state import CheckerState
from dille.exceptions.safe import safe
from dille.rules.rule import Rule
from dille.util.invocation_counter import RULE_INVOCATION

logger = logging.getLogger(__name__)

_EvalMethod: TypeAlias = "Callable[[RuleEvaluationContext], bool]"


class RuleEvalState(Enum):
    """
    Represents the three possible states of a rule evaluation.
    Uses basic three-valued logic to aggregate multiple results.
    """

    Passed = 0
    Failed = 1
    Error = -1

    def __and__(self, other):
        if not isinstance(other, RuleEvalState):
            return NotImplemented
        # Any combination with ERROR returns ERROR
        if self == RuleEvalState.Error or other == RuleEvalState.Error:
            return RuleEvalState.Error
        # Standard boolean logic for PASSED/FAILED
        return (
            RuleEvalState.Passed if (self == RuleEvalState.Passed and other == RuleEvalState.Passed) else RuleEvalState.Failed
        )

    def __or__(self, other):
        if not isinstance(other, RuleEvalState):
            return NotImplemented
        # Any combination with ERROR returns ERROR
        if self == RuleEvalState.Error or other == RuleEvalState.Error:
            return RuleEvalState.Error
        # Standard boolean logic for PASSED/FAILED
        return RuleEvalState.Passed if (self == RuleEvalState.Passed or other == RuleEvalState.Passed) else RuleEvalState.Failed

    def __invert__(self):  # This handles the 'not' operation using the ~ operator
        if self == RuleEvalState.Error:
            return RuleEvalState.Error
        return RuleEvalState.Failed if self == RuleEvalState.Passed else RuleEvalState.Passed


@dataclass
class RuleEvaluationContext:
    state: CheckerState
    call_node: nodes.Call
    rule: Rule


class RuleEvaluator:
    def __init__(self, state: CheckerState):
        self._state = state
        # The contexts of the rules that require look-ahead, in the order in which their calls were visited.
        self._deferred_contexts: list[RuleEvaluationContext] = list()

    @property
    def deferred_contexts(self) -> Sequence[RuleEvaluationContext]:
        """The contexts of the rules that require look-ahead and aren't evaluated yet, in the order of their calls."""
        deferred_contexts = tuple(self._deferred_contexts)
        return deferred_contexts

    def evaluate_rules_for_call(self, call_node: nodes.Call) -> Sequence[Rule]:
        """
        Identifies the rules for a call, evaluates them, and returns failures.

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
        failed_rules = list()
        for rule in rules_to_evaluate:
            context = RuleEvaluationContext(self._state, call_node, rule)
            eval_state = self._evaluate_rule(context)
            if eval_state == RuleEvalState.Failed:
                failed_rules.append(rule)
        if len(failed_rules) > 0:
            str_rules = ", ".join(f"{rule.name} ({rule.id})" for rule in failed_rules)
            logger.info(f'Call to "{func_id}" violated {len(failed_rules)} rules: {str_rules}')
        return failed_rules

    def evaluate_deferred_rules(self) -> Sequence[tuple[nodes.Call, Rule]]:
        """
        Evaluates the rules that require look-ahead, which `evaluate_rules_for_call` stored, and clears them.
        Returns each failure as the call that the rule was registered at, and the rule.

        Call this once the whole module is traced, so the rules can see the calls below their own.
        """
        # The stored contexts are cleared before they are evaluated, so a second call doesn't evaluate and report them
        # again, and a rule that raises doesn't leave them behind.
        deferred_contexts = self._deferred_contexts
        self._deferred_contexts = list()
        failures = list()
        for context in deferred_contexts:
            eval_state = self._evaluate_rule(context)
            if eval_state == RuleEvalState.Failed:
                failures.append((context.call_node, context.rule))
        if len(failures) > 0:
            str_rules = ", ".join(f"{rule.name} ({rule.id})" for _, rule in failures)
            logger.info(f"Deferred evaluation violated {len(failures)} rules: {str_rules}")
        return failures

    def clear_deferred_rules(self) -> None:
        """Drops the stored rules that require look-ahead without evaluating them."""
        if len(self._deferred_contexts) > 0:
            logger.warning(f"Dropping {len(self._deferred_contexts)} deferred rule evaluations without evaluating them.")
        self._deferred_contexts = list()

    def _evaluate_rule(self, context: RuleEvaluationContext) -> RuleEvalState:
        state = self._run_eval_method(context.rule.evaluator, context)
        if state is None:
            state = RuleEvalState.Error
        return state

    @safe
    def _run_eval_method(self, eval_method: _EvalMethod, context: RuleEvaluationContext) -> RuleEvalState:
        invocation_counter = self._state.invocation_counter
        try:
            passed = eval_method(context)
        except Exception:
            invocation_counter.count(RULE_INVOCATION, context.rule.id, failed_with_error=True)
            raise
        invocation_counter.count(RULE_INVOCATION, context.rule.id, failed_with_error=False)
        state = RuleEvalState.Passed if passed else RuleEvalState.Failed
        return state
