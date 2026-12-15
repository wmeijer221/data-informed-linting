from dataclasses import dataclass
from typing import Callable, Optional

from dille.definitions.definition import Definition


@dataclass(kw_only=True, frozen=True)
class Rule(Definition):
    name: str
    evaluator: Callable[..., bool]
    description: Optional[str] = None
    # Whether the rule needs the calls below the one it is registered at, so it is evaluated once the whole module is
    # traced instead of at its call.
    requires_look_ahead: bool = False
