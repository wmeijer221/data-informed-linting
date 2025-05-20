from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DataProperty:
    """Data class storing a single data property."""

    name: str
    value: Any
