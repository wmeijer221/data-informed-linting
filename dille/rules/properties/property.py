from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DataProperty:
    """Data class storing a single data property."""
    name: str
    value: Any
    granularity: str # e.g., e.g., postcondition, calculated, etc.