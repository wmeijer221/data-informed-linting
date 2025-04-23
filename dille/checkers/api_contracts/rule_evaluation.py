import astroid
from dataclasses import dataclass
from typing import Dict, Any, Callable
from enum import Enum

from dille.checkers.data_tracer import DataTracer
from dille.checkers.object_call_tracer import ObjectCallTracer
from dille.checkers.api_contracts.rule import Rule
from dille.util.indirect_function_loading import load_function_from_name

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

    meets_prereq = meets_constructor_requirement(context)
    if meets_prereq:
        evaluate_rule: EvaluationRule = load_function_from_name(
            context.rule.evaluator_function)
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

    result = RuleResult(
        context.rule, status, context.evaluated_ast_node, *context.args, **context.kwargs)
    return result


def meets_constructor_requirement(context: EvaluationContext) -> bool:
    """
    Evaluates whether the constructor prerequisite is met.
    For example, if some specific hyperparrameter needs to be set
    for the rule to be relevant.

    If there is no requirement, it is automatically met, but if
    there is a requirement that cannot be verified, it automatically
    fails to meet it.
    """
    # Tests if there is a prerequisite
    if context.rule.with_constructor_parameter is None:
        return True
    required_keywords = context.rule.with_constructor_parameter

    # Verifies the requirement.
    trace = context.call_tracer.get_trace_from_call(context.evaluated_ast_node)
    constructor = trace[0]
    observed_keywords = {kw.arg: kw for kw in constructor.keywords}

    for keyword, prerequisite in required_keywords.items():
        if keyword in observed_keywords:
            value = observed_keywords[keyword].value
            # TODO: This only supports constants, making it a source of false negatives.
            if isinstance(value, astroid.Const):
                observed_value = value.value
            else:
                return False
        else:
            observed_value = prerequisite.default

        if observed_value != prerequisite.required:
            return False

    return True
