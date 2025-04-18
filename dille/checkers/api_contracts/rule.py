import astroid
import importlib
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable, Sequence, Mapping
from enum import Enum

from dille.checkers.data_context import DatasetTracker
from dille.checkers.object_call_tracer import ObjectCallTracer

import logging

logger = logging.getLogger(__name__)


@dataclass
class Rule:
    id: str
    api: str
    endpoint: str
    version: str
    importance: str
    rule_name: str
    evaluator_function: str
    description: str
    parameters: Optional[Sequence[str]] = None
    threshold: Optional[Any] = None
    variables: Optional[Dict[str, Any]] = None


class RuleStatus(Enum):
    Passed = 0
    Failed = 1
    UndefinedContract = 2


@dataclass()
class EvaluationContext:
    rule: Rule
    evaluated_ast_node: astroid.NodeNG
    dataset_tracker: DatasetTracker
    call_tracer: ObjectCallTracer
    args: tuple
    kwargs: Dict[str, Any]

    def __init__(
        self,
        rule: Rule,
        evaluated_ast_node: astroid.NodeNG,
        dataset_tracker: DatasetTracker,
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
    status: RuleStatus
    evaluated_ast_node: astroid.NodeNG
    args: tuple
    kwargs: Dict[str, Any]

    def __init__(self, rule: Rule, status: RuleStatus, evaluated_ast_node: astroid.NodeNG, *args, **kwargs):
        self.rule = rule
        self.status = status
        self.evaluated_ast_node = evaluated_ast_node
        self.args = args
        self.kwargs = kwargs


def evaluate(context: EvaluationContext) -> RuleResult:
    """Evaluates a rule using its evaluator function in the provided code/data context."""

    evaluate_rule = _get_function(context.rule.evaluator_function)

    if evaluate_rule is None:
        logger.warning(
            f"Rule {context.rule.id} has no evaluator function. Skipping evaluation.")
        status = RuleStatus.UndefinedContract
    else:
        passed = evaluate_rule(context)
        # TODO: have the rules return the status instead of parsing it here.
        status = RuleStatus.Passed if passed else RuleStatus.Failed

    result = RuleResult(
        context.rule, status, context.evaluated_ast_node, *context.args, **context.kwargs)
    return result


def _get_function(func_spec: str) -> Callable[[EvaluationContext], bool]:
    """Load a function from a string specification (module.function_name)"""
    module_path, func_name = func_spec.rsplit(".", 1)
    module = importlib.import_module(module_path)
    function = getattr(module, func_name)
    if not isinstance(function, Callable):
        raise ValueError(f"Function {func_name} is not callable")
    return function
