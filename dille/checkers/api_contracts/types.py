import astroid
from collections.abc import Callable, Sequence
from typing import Tuple
from enum import Enum

from dille.checkers.data_context import DatasetTracker
from dille.checkers.properties.dataset_properties import DatasetProperties


class ContractStatus(Enum):
    Passed = 0
    Failed = 1
    UndefinedContract = 2


ContractResult = Tuple[ContractStatus, Sequence[Callable]]
# TODO: We currently have two definitions of this; one here, and one in the `rule` file
Contract = Callable[[astroid.Call, DatasetTracker], ContractResult]
ContractRule = Callable[[DatasetProperties], bool]
