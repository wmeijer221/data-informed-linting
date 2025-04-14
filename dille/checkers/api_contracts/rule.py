import importlib
from dataclasses import dataclass
from typing import Optional, Dict, Any, Callable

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
    api: str
    version: str
    importance: str  # "high", "medium", or "low"
    rule_name: str
    function: str
    evaluator_function: str
    evaluator_function_instance: Optional[Callable]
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

        # TODO: This is too hacky. In the future, we should just crash when we can't load the method.
        if data['evaluator_function'] is None:
            evaluator_function_instance = None
        else:
            try:
                evaluator_function_instance = _get_function(
                    data['evaluator_function'])
            except ImportError as e:
                logger.error(
                    f"Failed to load rule evaluator function {data['evaluator_function']}: {e}")
                evaluator_function_instance = None

        return cls(
            api=data['api'],
            version=data['version'],
            importance=data['importance'],
            rule_name=data['rule_name'],
            function=data['function'],
            evaluator_function=data['evaluator_function'],
            evaluator_function_instance=evaluator_function_instance,
            description=data['description'],
            threshold=threshold
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert Rule to dictionary (JSON-serializable)"""
        return {
            'api': self.api,
            'version': self.version,
            'importance': self.importance,
            'rule_name': self.rule_name,
            'function': self.function,
            'evaluator_function': self.evaluator_function,
            'description': self.description,
            'threshold': {
                'default': self.threshold.default,
                'note': self.threshold.note
            } if self.threshold else None
        }


def _get_function(func_spec: str):
    module_path, func_name = func_spec.rsplit('.', 1)
    module = importlib.import_module(module_path)
    return getattr(module, func_name)
