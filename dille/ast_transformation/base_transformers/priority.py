from collections.abc import Callable
from typing import Dict
from enum import IntEnum
from functools import wraps

from dille.ast_transformation.types import TransformerMethod


# _TRANSFORMER_PRIORITY: Dict[int, int] = dict()
_TRANSFORMER_PRIORITY_KEY = '__dille_transformer_priority'


class PriorityLevel(IntEnum):
    LEVEL_0 = 0
    LEVEL_1 = 100
    LEVEL_2 = 200
    LEVEL_3 = 300
    LEVEL_4 = 400
    LEVEL_5 = 500
    LEVEL_6 = 600
    LEVEL_7 = 700
    LEVEL_8 = 800
    LEVEL_9 = 900
    LEVEL_10 = 1000

    DEFAULT = LEVEL_5


def transformation_priority(priority: int):
    """
    A decorator to set a priority level on a method.
    Higher or lower numbers can represent higher priority depending on your use case.
    """
    def __register_importance(func: Callable):
        set_priority(func, priority)
        return func
    return __register_importance


def set_priority(transformer: Callable, priority: int):
    setattr(transformer, _TRANSFORMER_PRIORITY_KEY, priority)


def get_priority(transformer: Callable) -> int:
    if hasattr(transformer, _TRANSFORMER_PRIORITY_KEY):
        priority = getattr(transformer, _TRANSFORMER_PRIORITY_KEY)
        return priority
    return PriorityLevel.DEFAULT
