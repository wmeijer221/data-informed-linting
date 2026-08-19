from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes

from dille.astroid.kwargs.function_interface import FunctionInterface
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError


@dataclass
class Kwarg:
    """Data class for a single kwarg."""

    value: Any
    is_default: bool = False


class Kwargs:
    """
    Data class that stores keyword arguments.
    """

    def __init__(self, kwargs: dict[str, Kwarg]):
        self._kwargs: dict[str, Kwarg] = kwargs
        if any(not isinstance(key, str) for key in kwargs.keys()):
            raise DilleException("All kwargs must be string indexed")

    def get(self, keyword: str) -> Any:
        """
        Returns the argument associated with the specified keyword.
        Raises an exception if the requested keyword is not an
        `astroid.nodes.NodeNG` object.
        """
        argument = self._get_value(keyword)
        if not _is_astroid_kwarg_entry(argument):
            raise DilleException(f"Requested argument '{keyword}' is not an astroid object; received:", argument)
        return argument

    def _get_value(self, keyword: str) -> Any:
        if not self.has(keyword):
            raise DilleException(f"Requested keyword '{keyword}' does not exist in `Kwargs` object.")
        argument = self._kwargs[keyword]
        return argument.value

    def get_const(self, keyword: str) -> Any:
        argument = self._get_value(keyword)
        if isinstance(argument, nodes.Const):
            return argument.value
        elif _is_astroid_kwarg_entry(argument):
            raise DilleNotImplementedError(
                f"Getting constant for keyword `{keyword}` yielded an unexpected astroid object:", argument
            )
        else:
            return argument

    def has(self, key: str):
        has_key = key in self._kwargs
        return has_key

    def is_default_kwarg(self, key: str):
        is_default = key not in self._kwargs or self._kwargs[key].is_default
        return is_default

    def keywords(self) -> Sequence[str]:
        return list(self._kwargs.keys())


def _is_astroid_kwarg_entry(val):
    _is_astroid_kwarg_entry = isinstance(val, nodes.NodeNG) or (
        isinstance(val, Sequence) and all(isinstance(ele, nodes.NodeNG) for ele in val)
    )
    return _is_astroid_kwarg_entry


def build_kwargs_from_call(call_node: nodes.Call, interface: FunctionInterface, set_defaults: bool) -> Kwargs:
    """Factory method to build a Kwargs object."""
    result = dict()

    # Handle positional arguments
    vararg_values = list()
    for i, arg_node in enumerate(call_node.args):
        if i < len(interface.args):
            result[interface.args[i]] = Kwarg(arg_node)
        elif interface.varargs:
            # Could be part of *args
            vararg_values.append(arg_node)
    if interface.varargs is not None:
        result.setdefault(interface.varargs, Kwarg(value=vararg_values, is_default=len(vararg_values) == 0))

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
