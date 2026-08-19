import logging
import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from functools import reduce

import astroid.nodes as nodes

from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs_from_call
from dille.definitions.prerequisites.evaluate import PrerequisiteEvaluator
from dille.exceptions.safe import safe
from dille.rules.rule import BasicRule, CompositeRule, Rule
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver
from dille.util.importing.dynamic_imports import import_object

logger = logging.getLogger(__name__)


_OPERATOR_MAP = {"and": operator.and_, "or": operator.or_, "not": operator.not_}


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
    property_resolver: PropertyResolver
    call_node: nodes.Call
    call_tracer: CallTracer
    data_tracer: DataTracer
    rule: BasicRule
    kwargs: EnrichedKwargs


class RuleEvaluator:
    def __init__(
        self,
        data_tracer: DataTracer,
        call_tracer: CallTracer,
        property_helper: PropertyResolver,
        rules: Mapping[str, Sequence[Rule]],
        is_allowed_rule: Callable[[Rule], bool],
    ):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._property_helper = property_helper
        self._rules = rules
        self._prerequisite_evaluator = PrerequisiteEvaluator(self._data_tracer, self._call_tracer)
        self._name_resolver = CallNameResolver(self._data_tracer)
        self._is_allowed_rule = is_allowed_rule

    def evaluate_rules_for_call(self, call_node: nodes.Call) -> Sequence[Rule]:
        """
        Identifies what rule(s) should be evaluated, tests their prerequisites,
        and performs the evaluation, returning its results.
        """
        func_id = self._name_resolver.resolve(call_node)
        if func_id is None:
            return list()

        if func_id not in self._rules:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            func_id = self._name_resolver.resolve(call_node)
            return list()

        logger.info(f"Evaluating contract for '{func_id}'")
        rules = self._rules[func_id]
        rules = [rule for rule in rules if self._is_allowed_rule(rule)]
        prereqs = [
            self._prerequisite_evaluator.meets_parameter_set_requirement,
            self._prerequisite_evaluator.meets_parameter_set_to_requirement,
            self._prerequisite_evaluator.meets_constructor_set_requirement,
            self._prerequisite_evaluator.meets_constructor_set_to_requirement,
        ]
        # TODO: If we pass the constructor's name to the prerequisite somehow,
        # it will be much faster.
        rules = [rule for rule in rules if all(prereq(rule, call_node) for prereq in prereqs)]
        failed_rules = [rule for rule in rules if self.evaluate(call_node, rule) == RuleEvalState.Failed]
        if len(failed_rules) > 0:
            str_rules = ", ".join(
                f"{rule.rule_name} ({rule.id}{"; depricated" if rule.is_depricated else ""})" for rule in failed_rules
            )
            logger.info(f'Call to "{func_id}" violated {len(failed_rules)} rules: {str_rules}')
        return failed_rules

    def evaluate(self, node: nodes.Call, rule: Rule) -> RuleEvalState:
        if isinstance(rule, CompositeRule):
            return self.composite(node, rule)
        return self._evaluate_basic_rule(node, rule)

    def _evaluate_basic_rule(self, node: nodes.Call, rule: BasicRule) -> RuleEvalState:
        eval_method = import_object(rule.evaluator_function)
        kwargs = build_enriched_kwargs_from_call(node, self._data_tracer)
        context = RuleEvaluationContext(self._property_helper, node, self._call_tracer, self._data_tracer, rule, kwargs)
        state = self._run_eval_method(eval_method, context)
        if state is None:
            state = RuleEvalState.Error
        return state

    @safe
    def _run_eval_method(self, eval_method: Callable, context: RuleEvaluationContext) -> RuleEvalState:
        passed = eval_method(context)
        state = RuleEvalState.Passed if passed else RuleEvalState.Failed
        return state

    def composite(self, node: nodes.Call, rule: CompositeRule) -> RuleEvalState:
        # TODO: Validate this when loading the rules.
        assert isinstance(rule.variables, dict), type(rule.variables)
        op = rule.variables["operator"]
        if op not in _OPERATOR_MAP:
            raise ValueError(f"Using unsupported operator {operator}")
        op = _OPERATOR_MAP[op]
        sub_results = [self._evaluate_basic_rule(node, subrule) for subrule in rule.sub_rules]
        if op == operator.not_:
            if len(sub_results) != 1:
                raise ValueError("Using not operator with multiple results.")
            res = op(sub_results[0])
            return res
        res = reduce(op, sub_results)
        return res
