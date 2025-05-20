from dataclasses import dataclass
from typing import Optional, TypeVar
from collections.abc import Mapping

T = TypeVar("T")


@dataclass
class CalculatedGuarantee:
    value: T | Mapping[str, T]
    is_aggregate: Optional[bool] = False
    is_tuple: Optional[bool] = False

    def __post_init__(self):
        if self.is_aggregate:
            if self.is_tuple:
                assert all(
                    isinstance(v, dict) for v in self.value
                ), f"Guarantee {type(self.value)} is not a tuple of dicts"
            else:
                assert isinstance(self.value, dict), f"Guarantee {type(self.value)} is not a dict"
