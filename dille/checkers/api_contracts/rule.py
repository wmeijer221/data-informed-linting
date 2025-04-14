import sys
import astroid
import importlib
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable, Sequence, Mapping
from enum import Enum

from dille.checkers.data_context import DatasetTracker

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
    importance: str  # "high", "medium", or "low"
    rule_name: str
    evaluator_function: str
    description: str
    threshold: Optional[Threshold] = None

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Rule':
        """Create Rule from dictionary data"""
        threshold_data = data.get('threshold')
        threshold = Threshold(
            default=threshold_data.get('default') if threshold_data else None,
            note=threshold_data.get('note') if threshold_data else None
        ) if threshold_data else None

        return cls(
            id=data['id'],
            api=data['api'],
            version=data['version'],
            importance=data['importance'],
            rule_name=data['rule_name'],
            evaluator_function=data['evaluator_function'],
            description=data['description'],
            threshold=threshold
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert Rule to dictionary (JSON-serializable)"""
        return {
            "id": self.id,
            'api': self.api,
            'version': self.version,
            'importance': self.importance,
            'rule_name': self.rule_name,
            'evaluator_function': self.evaluator_function,
            'description': self.description,
            'threshold': {
                'default': self.threshold.default,
                'note': self.threshold.note
            } if self.threshold else None
        }


class RuleStatus(Enum):
    Passed = 0
    Failed = 1
    UndefinedContract = 2


EvaluatorFunction = Callable[[Rule, astroid.NodeNG,
                              DatasetTracker, Sequence, Mapping], bool]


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


def evaluate(rule: Rule, evaluated_ast_node: astroid.NodeNG, dataset_tracker: DatasetTracker, *args, **kwargs) -> RuleResult:
    """Evaluates a rule using its evaluator function in the provided code/data context."""

    # TODO: This is too hacky. In the future, we should just crash when we can't load the method.
    # In any case, this should be evaluated on load, not when it's evaluated.
    try:
        evaluate_rule = _get_function(rule.evaluator_function)
    except:
        evaluate_rule = None

    if evaluate_rule is None:
        logger.warning(
            f"Rule {rule.id} has no evaluator function. Skipping evaluation.")
        status = RuleStatus.UndefinedContract
    else:
        passed = evaluate_rule(evaluated_ast_node, dataset_tracker,
                               *args, **kwargs)
        # TODO: have the rules return the status instead of parsing it here.
        status = RuleStatus.Passed if passed else RuleStatus.Failed

    result = RuleResult(rule, status, evaluated_ast_node, *args, **kwargs)
    return result


def _get_function(func_spec: str) -> EvaluatorFunction:
    module_path, func_name = func_spec.rsplit('.', 1)
    module = importlib.import_module(module_path)
    function = getattr(module, func_name)
    if not isinstance(function, Callable):
        raise ValueError(f"Function {func_name} is not callable")
    return function
