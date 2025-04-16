import astroid
import importlib
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable, Sequence
from enum import Enum

from dille.checkers.data_context import DatasetTracker
from dille.checkers.object_call_tracer import ObjectCallTracer

import logging

logger = logging.getLogger(__name__)


@dataclass
class Threshold:
    """Represents threshold values for a rule"""

    default: Optional[float] = None
    note: Optional[str] = None


@dataclass
class Rule:
    """Represents a single input data validation rule"""

    id: str
    api: str
    version: str
    importance: str
    rule_name: str
    evaluator_function: str
    description: str
    parameter_keys: Optional[Sequence[str]] = None
    threshold: Optional[Threshold] = None
    variables: Optional[Dict[str, Any]] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Rule | None":
        """Create Rule from dictionary data"""
        # TODO: specifying keys like this is unsustainable and adds A LOT of bloat to the rule files.
        parameter_keys = data["parameter_keys"] if "parameter_keys" in data else None
        threshold_data = data.get("threshold")
        threshold = (
            Threshold(
                default=threshold_data.get("default") if threshold_data else None,
                note=threshold_data.get("note") if threshold_data else None,
            )
            if threshold_data
            else None
        )
        variables = data["variables"] if "variables" in data else None

        try:
            instance = cls(
                id=data["id"],
                api=data["api"],
                version=data["version"],
                importance=data["importance"],
                rule_name=data["rule_name"],
                evaluator_function=data["evaluator_function"],
                description=data["description"],
                parameter_keys=parameter_keys,
                threshold=threshold,
                variables=variables,
            )
            return instance
        except KeyError as missing_field:
            logger.warning(
                f"Missing required field in rule data: rule ID={data['id']}"
                f", missing field={missing_field} (can be ignored if rule is a template)"
            )
            return None

    def to_dict(self) -> Dict[str, Any]:
        """Convert Rule to dictionary (JSON-serializable)"""
        return {
            "id": self.id,
            "api": self.api,
            "version": self.version,
            "importance": self.importance,
            "rule_name": self.rule_name,
            "evaluator_function": self.evaluator_function,
            "description": self.description,
            "keys": self.keys,
            "threshold": {"default": self.threshold.default, "note": self.threshold.note} if self.threshold else None,
            "variables": self.variables if self.variables else None,
        }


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

    # TODO: This is too hacky. In the future, we should just crash when we can't load the method.
    # In any case, this should be evaluated on load, not when it's evaluated.
    # try:
    evaluate_rule = _get_function(context.rule.evaluator_function)
    # except Exception as _:
    # evaluate_rule = None

    if evaluate_rule is None:
        logger.warning(f"Rule {context.rule.id} has no evaluator function. Skipping evaluation.")
        status = RuleStatus.UndefinedContract
    else:
        passed = evaluate_rule(context)
        # TODO: have the rules return the status instead of parsing it here.
        status = RuleStatus.Passed if passed else RuleStatus.Failed

    result = RuleResult(context.rule, status, context.evaluated_ast_node, *context.args, **context.kwargs)
    return result


def _get_function(func_spec: str) -> Callable[[EvaluationContext], bool]:
    """Load a function from a string specification (module.function_name)"""
    module_path, func_name = func_spec.rsplit(".", 1)
    module = importlib.import_module(module_path)
    function = getattr(module, func_name)
    if not isinstance(function, Callable):
        raise ValueError(f"Function {func_name} is not callable")
    return function
