from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True, kw_only=True)
class ConstructorParameterPrerequisite:
    with_constructor_parameter: Optional[Mapping[str, Any]] = None
    without_constructor_parameter: Optional[Mapping[str, Any]] = None
