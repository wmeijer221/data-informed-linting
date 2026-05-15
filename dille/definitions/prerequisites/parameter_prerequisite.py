from dataclasses import dataclass
from typing import Any, Optional

from dille.exceptions.dille_exception import DilleException


@dataclass(frozen=True, kw_only=True)
class CallParameterPrerequisite:
    """
    Allows you to specify whether the definition applies to cases
    where a method parameter is (not) set to any value, and when a
    parameter is set (not) to a specific value (the former does NOT
    account for default values, the latter does).
    """

    with_set_call_parameter: Optional[list[str]] = None
    without_set_call_parameter: Optional[list[str]] = None
    with_call_parameter: Optional[dict[str, Any]] = None
    without_call_parameter: Optional[dict[str, Any]] = None

    def __post_init__(self):
        if self.with_set_call_parameter is not None and not isinstance(self.with_set_call_parameter, list):
            raise DilleException("with_set_call_parameter must be None or a list")
        if self.without_set_call_parameter is not None and not isinstance(self.without_set_call_parameter, list):
            raise DilleException("without_set_call_parameter must be None or a list")
        if self.with_call_parameter is not None and not isinstance(self.with_call_parameter, dict):
            raise DilleException("with_call_parameter must be None or a dict")
        if self.without_call_parameter is not None and not isinstance(self.without_call_parameter, dict):
            raise DilleException("without_call_parameter must be None or a dict")
        if hasattr(super(), "__post_init__"):
            super().__post_init__()


@dataclass(frozen=True, kw_only=True)
class ConstructorParameterPrerequisite:
    """
    Allows you to specify whether the definition applies to cases
    where a constructor parameter is (not) set to any value, and when a
    parameter is (not) set to a specific value (the former does NOT
    account for default values, the latter does).
    """

    with_set_constructor_parameter: Optional[list[str]] = None
    without_set_constructor_parameter: Optional[list[str]] = None
    with_constructor_parameter: Optional[dict[str, Any]] = None
    without_constructor_parameter: Optional[dict[str, Any]] = None

    def __post_init__(self):
        if self.with_set_constructor_parameter is not None and not isinstance(self.with_set_constructor_parameter, list):
            raise DilleException("with_set_constructor_parameter must be None or a list")
        if self.without_set_constructor_parameter is not None and not isinstance(self.without_set_constructor_parameter, list):
            raise DilleException("without_set_constructor_parameter must be None or a list")
        if self.with_constructor_parameter is not None and not isinstance(self.with_constructor_parameter, dict):
            raise DilleException("with_constructor_parameter must be None or a dict")
        if self.without_constructor_parameter is not None and not isinstance(self.without_constructor_parameter, dict):
            raise DilleException("without_constructor_parameter must be None or a dict")
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
