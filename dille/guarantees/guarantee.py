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
    calculator: Optional[str] = None
    value: Optional[Any] = None
    variables: Optional[Mapping[str, Any]] = None

    def __post_init__(self):
        assert self.calculator is None or self.value is None, \
            "Must define either calculator or value"
        assert not (self.calculator is None and self.value is None), \
            "Cannot define both value and calculator"
