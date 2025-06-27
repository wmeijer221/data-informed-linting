from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional, List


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
        assert self.with_set_call_parameter is None or isinstance(
            self.with_set_call_parameter, list)
        assert self.without_set_call_parameter is None or isinstance(
            self.without_set_call_parameter, list)
        assert self.with_call_parameter is None or isinstance(
            self.with_call_parameter, dict)
        assert self.without_call_parameter is None or isinstance(
            self.without_call_parameter, dict)
        if hasattr(super(), '__post_init__'):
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
        assert self.with_set_constructor_parameter is None or isinstance(
            self.with_set_constructor_parameter, list)
        assert self.without_set_constructor_parameter is None or isinstance(
            self.without_set_constructor_parameter, list)
        assert self.with_constructor_parameter is None or isinstance(
            self.with_constructor_parameter, dict)
        assert self.without_constructor_parameter is None or isinstance(
            self.without_constructor_parameter, dict)
        if hasattr(super(), '__post_init__'):
            super().__post_init__()
