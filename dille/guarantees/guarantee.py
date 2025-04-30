from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class Guarantee:
    id: str
    api: str
    endpoint: str
    version: str
    name: str
    calculator: str
    description: str
    variables: Optional[Dict[str, Any]] = None
