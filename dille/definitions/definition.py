from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True, kw_only=True)
class Definition:
    id: str
    api: str
    endpoint: str
    parameters: Optional[Sequence[str]] = None
    # TODO: move `version` up to `Definition` instead of subclasses?
    # TODO: api endpoints need to be defined as a separate class and stored separately from Definitions as it's highly reused.
    # This should be a full specification, including parameters, defaults, etc., meaning that not doing so
    # would clutter definitionf files with duplicate definitions
