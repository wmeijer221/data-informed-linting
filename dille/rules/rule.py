from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Any

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    CallParameterPrerequisite,
)


@dataclass(frozen=True, kw_only=True)
class Rule(Definition, ConstructorParameterPrerequisite, CallParameterPrerequisite):
    version: str
    importance: str
    rule_name: str
    evaluator_function: str
    description: str
    threshold: Optional[Any] = None
    variables: Optional[Mapping[str, Any]] = None

    def __str__(self):
        return f"{self.rule_name} ({self.id}): {self.evaluator_function}"
