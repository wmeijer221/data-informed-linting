from collections.abc import Sequence, Mapping
from dataclasses import dataclass
from typing import Any

import astroid

from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


@dataclass
class Kwarg:
    """Data class for a single kwarg."""
    value: Any
    is_default: bool = False


KwargMapping = Mapping[str, Kwarg | Sequence[Kwarg]]


class Kwargs:
    """
    Data class that stores keyword arguments.
    """
    def __init__(self, kwargs: KwargMapping):
        self._kwargs = kwargs
        assert all(isinstance(key, str) for key in kwargs.keys()), \
            "kwargs must be string indexed"

    def _get_kwarg_as_value(self, key: str) -> Kwarg:
        kwarg = self._kwargs.get(key)
        if isinstance(kwarg, Sequence):
            kwarg = [ele.value for ele in kwarg]
        else:
            kwarg = kwarg.value
        return kwarg

    def get(self, key: str) -> astroid.NodeNG | Sequence[astroid.NodeNG]:
        assert isinstance(key, str), "Passed key must be a string"
        kwarg = self._get_kwarg_as_value(key)
        assert is_astroid_kwarg_entry(kwarg), "Returned value is not an astroid object."
        return kwarg

    def get_const(self, key: str) -> Any:
        assert isinstance(key, str), "Passed key must be a string"
        kwarg = self._get_kwarg_as_value(key)
        if kwarg is None:
            return kwarg
        elif isinstance(kwarg, astroid.Const):
            return kwarg.value
        elif is_astroid_kwarg_entry(kwarg):
            # NOTE: ConstantHelper.get_const is dependent on this specific exception.
            raise DilleNotImplementedError("Resolving astroid objects is not implemented", kwarg)
        else:
            return kwarg

    def has(self, key: str):
        assert isinstance(key, str), "Passed key must be a string"
        has_key = key in self._kwargs
        return has_key

    def is_default_kwarg(self, key: str):
        is_default = key not in self._kwargs or self._kwargs[key].is_default
        return is_default


def is_astroid_kwarg_entry(val):
    _is_astroid_kwarg_entry = (
        isinstance(val, astroid.NodeNG) or (
            isinstance(val, Sequence) and
            all(isinstance(ele, astroid.NodeNG) for ele in val)
        )
    )
    return _is_astroid_kwarg_entry
