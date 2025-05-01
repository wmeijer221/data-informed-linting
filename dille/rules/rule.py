from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Optional, Any

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import ConstructorParameterPrerequisite


@dataclass(frozen=True, kw_only=True)
class Rule(ConstructorParameterPrerequisite, Definition):
    version: str
    importance: str
    rule_name: str
    evaluator_function: str
    description: str
    parameters: Optional[Sequence[str]] = None
    threshold: Optional[Any] = None
    variables: Optional[Mapping[str, Any]] = None
