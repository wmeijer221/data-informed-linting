from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True, kw_only=True)
class CallParameterPrerequisite:
    """
    Allows you to specify whether the definition applies to cases
    where a method parameter is (not) set to any value, and when a
    parameter is set (not) to a specific value (the former does NOT
    account for default values, the latter does).
    """
    with_set_call_parameter: Optional[Sequence[str]] = None
    without_set_call_parameter: Optional[Sequence[str]] = None
    with_call_parameter: Optional[Mapping[str, Any]] = None
    without_call_parameter: Optional[Mapping[str, Any]] = None


@dataclass(frozen=True, kw_only=True)
class ConstructorParameterPrerequisite:
    """
    Allows you to specify whether the definition applies to cases
    where a constructor parameter is (not) set to any value, and when a
    parameter is (not) set to a specific value (the former does NOT
    account for default values, the latter does).
    """
    with_set_constructor_parameter: Optional[Sequence[str]] = None
    without_set_constructor_parameter: Optional[Sequence[str]] = None
    with_constructor_parameter: Optional[Mapping[str, Any]] = None
    without_constructor_parameter: Optional[Mapping[str, Any]] = None
