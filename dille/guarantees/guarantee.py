from dataclasses import dataclass
from typing import Optional, Any
from collections.abc import Mapping

from dille.definitions.definition import Definition


@dataclass
class Guarantee(Definition):
    version: str
    name: str
    description: str = None
    calculator: Optional[str] = None
    value: Optional[Any] = None
    variables: Optional[Mapping[str, Any]] = None

    def __init__(
        self,
        id: str,
        api: str,
        endpoint: str,
        version: str,
        name: str,
        description: str,
        calculator: str | None = None,
        value: Any | None = None,
        variables: Mapping[str, Any] | None = None,
    ):
        super().__init__(id, api, endpoint)
        self.version = version
        self.name = name
        self.description = description
        assert calculator is None or value is None, "Must define either calculator or value"
        assert not (calculator is None and value is None), "Cannot define both value and calculator"
        self.calculator = calculator
        self.value = value
        self.variables = variables
