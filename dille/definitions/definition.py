from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, TypeVar

T = TypeVar("T")

_FULL_ENDPOINT_FORMAT = "{api}.{endpoint}"


@dataclass(frozen=True, kw_only=True)
class Definition:
    id: str
    api: str
    endpoint: str
    version: str
    # TODO: Make `variables` private
    variables: Optional[Mapping[str, T]] = None
    is_depricated: bool = False

    def get_variable(self, key: str) -> T:
        if self.variables is None or key not in self.variables:
            raise KeyError(f'Variable "{key}" is not defined in rule {self.__class__.__name__} {self.id}')
        var = self.variables[key]
        return var

    def safe_get_variable(self, key: str, default: T) -> T:
        if self.variables is None or key not in self.variables:
            return default
        var = self.variables[key]
        return var

    def has_variable(self, key: str) -> bool:
        if self.variables is None:
            return False
        has_var = key in self.variables
        return has_var

    def get_full_endpoint(self) -> str:
        """
        Returns the full endpoint, combining the
        definition's API and endpoint fields.
        """
        full_endpoint = _FULL_ENDPOINT_FORMAT.format(api=self.api, endpoint=self.endpoint)
        return full_endpoint
