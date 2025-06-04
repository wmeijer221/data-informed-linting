from dataclasses import dataclass
from typing import Optional, Any
from collections.abc import Sequence

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    CallParameterPrerequisite,
)


@dataclass(frozen=True, kw_only=True)
class Guarantee(Definition, ConstructorParameterPrerequisite, CallParameterPrerequisite):
    name: str
    description: str = None
    applies_to: Sequence[str]
    target_parameter_name: Optional[str] = None
    calculator: Optional[str] = None
    value: Optional[Any] = None

    def __post_init__(self):
        assert self.calculator is None or self.value is None, "Must define either calculator or value"
        assert not (self.calculator is None and self.value is None), "Cannot define both value and calculator"

    def __str__(self):
        return f"{self.name} ({self.id}): {self.calculator or self.value}"
