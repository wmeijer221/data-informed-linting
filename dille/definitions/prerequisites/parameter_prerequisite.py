from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True, kw_only=True)
class ParameterPrerequisite:
    # TODO: Keyword might not be sufficient, as some parameters might be only positional?
    keyword: Any
    required: Any
    default: Any


KeyWordPrerequisites = Mapping[str, ParameterPrerequisite]


@dataclass(frozen=True, kw_only=True)
class ConstructorParameterPrerequisite:
    with_constructor_parameter: Optional[KeyWordPrerequisites] = None
