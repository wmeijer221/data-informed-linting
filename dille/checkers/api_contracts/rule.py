from dataclasses import dataclass
from typing import Optional, Dict, Any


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
            api=data['api'],
            version=data['version'],
            importance=data['importance'],
            rule_name=data['rule_name'],
            function=data['function'],
            evaluator_function=data['evaluator_function'],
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
