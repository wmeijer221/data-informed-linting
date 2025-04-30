from dataclasses import dataclass
from typing import Optional, Dict, Any

from dille.definitions.definition import Definition


@dataclass
class Guarantee(Definition):
    version: str
    name: str
    calculator: str
    description: Optional[str] = None
    variables: Optional[Dict[str, Any]] = None
