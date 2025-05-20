from dataclasses import dataclass
from enum import Enum
from typing import Dict, Any, Callable

import astroid

from dille.rules.rule import Rule
from dille.tracing.data_tracing.data_tracer import DataTracer
from dille.tracing.call_tracing.object_call_tracer import ObjectCallTracer
from dille.util.dynamic_imports import load_function_from_name
from dille.definitions.prerequisites.evaluate import meets_constructor_requirement

import logging

logger = logging.getLogger(__name__)

EvaluationRule = Callable[["EvaluationContext"], bool]


class EvaluationStatus(Enum):
    Passed = 0  # The rule is met.
    Failed = 1  # The rule is not met.
    UndefinedContract = 2  # There is no way to evaluate the rule.
    Irrelevant = 3  # The rule is irrelevant given the context.
    Error = 4  # Couldn't evaluate the rule because it threw an error.


@dataclass()
class EvaluationContext:
    rule: Rule
    evaluated_ast_node: astroid.NodeNG
    dataset_tracker: DataTracer
    call_tracer: ObjectCallTracer
    args: tuple
    kwargs: Dict[str, Any]

    def __init__(
        self,
        rule: Rule,
        evaluated_ast_node: astroid.NodeNG,
        dataset_tracker: DataTracer,
        call_tracer: ObjectCallTracer,
        *args,
        **kwargs,
    ):
        self.rule = rule
        self.evaluated_ast_node = evaluated_ast_node
        self.dataset_tracker = dataset_tracker
        self.call_tracer = call_tracer
        self.args = args
        self.kwargs = kwargs


@dataclass
class RuleResult:
    """Represents the result of a rule evaluation"""

    rule: Rule
    status: EvaluationStatus
    evaluated_ast_node: astroid.NodeNG
    args: tuple
    kwargs: Dict[str, Any]

    def __init__(self, rule: Rule, status: EvaluationStatus, evaluated_ast_node: astroid.NodeNG, *args, **kwargs):
        self.rule = rule
        self.status = status
        self.evaluated_ast_node = evaluated_ast_node
        self.args = args
        self.kwargs = kwargs


def evaluate(context: EvaluationContext) -> RuleResult:
    """Evaluates a rule using its evaluator function in the provided code/data context."""

    # TODO: Add rules that check the inverse; i.e., if the data has some property, some constructor argument should be set.
    # TODO: How to handle forward looking rules?
    # (e.g., if the data has some property that must be accounted for using some other method.)
    meets_prereq = meets_constructor_requirement(context.rule, context.evaluated_ast_node, context.call_tracer)
    if meets_prereq:
        evaluate_rule: EvaluationRule = load_function_from_name(context.rule.evaluator_function)
        try:
            passed = evaluate_rule(context)
            # TODO: have the rules return the status instead of parsing it here.
            status = EvaluationStatus.Passed if passed else EvaluationStatus.Failed
        except Exception as e:
            # Default error handling behavior is to ignore the error
            # as another rule could (should) explain why it happens.
            logger.error(e)
            status = EvaluationStatus.Error
    else:
        status = EvaluationStatus.Irrelevant

    result = RuleResult(context.rule, status, context.evaluated_ast_node, *context.args, **context.kwargs)
    return result
