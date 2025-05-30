from collections.abc import Mapping
from dataclasses import dataclass
from typing import Optional, Any


@dataclass(frozen=True, kw_only=True)
class Definition:
    id: str
    api: str
    endpoint: str
    version: str
    variables: Optional[Mapping[str, Any]] = None
