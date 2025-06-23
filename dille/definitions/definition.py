from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, TypeVar

T = TypeVar("T")


@dataclass(frozen=True, kw_only=True)
class Definition:
    id: str
    api: str
    endpoint: str
    version: str
    # TODO: Make `variables` private
    variables: Optional[Mapping[str, T]] = None

    def get_variable(self, key: str) -> T:
        if self.variables is None:
            raise ValueError(
                f"Variables are not defined in {self.__class__.__name__} {self.id}")
        if key not in self.variables:
            raise KeyError(
                f'Variable "{key}" is not defined in rule {self.__class__.__name__} {self.id}')
        var = self.variables[key]
        return var

    def has_variable(self, key: str) -> bool:
        if self.variables is None:
            return False
        has_var = key in self.variables
        return has_var
