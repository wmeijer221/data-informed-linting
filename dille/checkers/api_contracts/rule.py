from dataclasses import dataclass
from typing import Optional, Dict, Any, Sequence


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
