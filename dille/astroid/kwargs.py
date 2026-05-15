from dille.astroid.function_interface import FunctionInterface
from collections.abc import Sequence, Mapping
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.exceptions.dille_exception import DilleException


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
        if any(not isinstance(key, str) for key in kwargs.keys()):
            raise DilleException("Allkwargs must be string indexed")

    def _get_kwarg_as_value(self, key: str) -> Kwarg:
        kwarg = self._kwargs.get(key)
        if isinstance(kwarg, Sequence):
            kwarg = [ele.value for ele in kwarg]
        else:
            kwarg = kwarg.value
        return kwarg

    def get(self, key: str) -> nodes.NodeNG | Sequence[nodes.NodeNG]:
        # TODO: consider implementing a helper method that returns either NodeNG or a Sequence
        # This would make downstream typing easier.
        if not isinstance(key, str):
            raise DilleException("Passed key must be a string")
        kwarg = self._get_kwarg_as_value(key)
        if not is_astroid_kwarg_entry(kwarg):
            raise DilleException("Returned value is not an astroid object.")
        return kwarg  # type: ignore

    def get_const(self, key: str) -> Any:
        if not isinstance(key, str):
            raise DilleException("Passed key must be a string")
        kwarg = self._get_kwarg_as_value(key)
        if kwarg is None:
            return kwarg
        elif isinstance(kwarg, nodes.Const):
            return kwarg.value
        elif is_astroid_kwarg_entry(kwarg):
            # NOTE: ConstantHelper.get_const is dependent on this specific exception.
            raise DilleNotImplementedError("Resolving astroid objects is not implemented", kwarg)
        else:
            return kwarg

    def has(self, key: str):
        if not isinstance(key, str):
            raise DilleException("Passed key must be a string")
        has_key = key in self._kwargs
        return has_key

    def is_default_kwarg(self, key: str):
        is_default = key not in self._kwargs or self._kwargs[key].is_default
        return is_default

    def keywords(self) -> Sequence[str]:
        return list(self._kwargs.keys())


def is_astroid_kwarg_entry(val):
    _is_astroid_kwarg_entry = isinstance(val, nodes.NodeNG) or (
        isinstance(val, Sequence) and all(isinstance(ele, nodes.NodeNG) for ele in val)
    )
    return _is_astroid_kwarg_entry


# TODO: wrap this in a builder class and separate the different stages into separate methods.
def extract_call_arguments(call_node: nodes.Call, interface: FunctionInterface, set_defaults: bool) -> Kwargs:  # noqa: C901
    result = dict()

    # Handle positional arguments
    for i, arg_node in enumerate(call_node.args):
        if i < len(interface.args):
            result[interface.args[i]] = Kwarg(arg_node)
        elif interface.varargs:
            # Could be part of *args
            result.setdefault(interface.varargs, []).append(Kwarg(arg_node))

    # Handle keyword arguments
    for keyword in call_node.keywords:
        if keyword.arg is None and interface.varkw:
            # This is a **kwargs usage: func(**some_dict)
            result.setdefault(interface.varkw, []).append(Kwarg(keyword.value))
        elif keyword.arg in interface.kwonlyargs or keyword.arg in interface.args:
            result[keyword.arg] = Kwarg(keyword.value)
        elif interface.varkw:
            # Possibly belongs to **kwargs
            result.setdefault(interface.varkw, []).append(Kwarg(keyword.value))

    # Handle default arguments
    if set_defaults:
        for keyword, value in interface.defaults.items():
            if keyword in result:
                continue
            result[keyword] = Kwarg(value, is_default=True)

    # Set `self` keyword if there is one.
    if interface.self is not None:
        int_self = call_node.func
        if not isinstance(int_self, nodes.Attribute):
            raise DilleNotImplementedError("Extract self argument type", int_self)
        int_self = int_self.expr
        result[interface.self] = Kwarg(int_self)

    kwargs = Kwargs(result)

    return kwargs
