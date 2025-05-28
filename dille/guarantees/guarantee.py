from dataclasses import dataclass
from typing import Optional, Any
from collections.abc import Mapping

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import ConstructorParameterPrerequisite


@dataclass(frozen=True, kw_only=True)
class Guarantee(Definition, ConstructorParameterPrerequisite):
    version: str
    name: str
    description: str = None
    applies_to: Optional[str] = "return"
    target_parameter_name: Optional[str] = None
    calculator: Optional[str] = None
    value: Optional[Any] = None
    variables: Optional[Mapping[str, Any]] = None

    def __post_init__(self):
        assert self.calculator is None or self.value is None, "Must define either calculator or value"
        assert not (
            self.calculator is None and self.value is None), "Cannot define both value and calculator"
        assert self.applies_to in {"return", "parameter"}
        assert not (
            self.applies_to == "return" and self.target_parameter_name is not None
        ), f"You cannot define a target parameter name when applies_to='{self.applies_to}'"
        assert not (
            self.applies_to == "parameter" and self.target_parameter_name is None
        ), "When applied_to='parameter' you must set target_parameter name"

    def __str__(self):
        return f'{self.name} ({self.id}): {self.calculator or self.value}'
