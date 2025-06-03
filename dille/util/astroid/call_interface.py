from collections.abc import Sequence
from dataclasses import dataclass, field
import inspect
from types import FunctionType, MethodType
from typing import Union, List, Optional, Dict, Any

import astroid

from dille.util.astroid.call_name import get_function_id_from_call
from dille.util.dynamic_imports import import_object


class Kwargs:
    def __init__(self, kwargs: dict):
        self._kwargs = kwargs
        assert all(isinstance(key, str) for key in kwargs.keys()), \
            "kwargs must be string indexed"

    def get(self, key: str) -> astroid.NodeNG | Sequence[astroid.NodeNG]:
        assert isinstance(key, str), "Passed key must be a string"
        val = self._kwargs.get(key)
        assert is_astroid_kwarg_entry(val), \
            "Returned value is not an astroid object."
        return val

    def get_const(self, key: str) -> Any:
        assert isinstance(key, str), "Passed key must be a string"
        val = self._kwargs[key]
        if isinstance(val, astroid.Const):
            return val.value
        elif is_astroid_kwarg_entry(val):
            raise NotImplementedError(f"Cannot resolve astroid object '{type(val)}'")
        else:
            return val


@dataclass
class FunctionInterface:
    args: List[str] = field(default_factory=list)
    kwonlyargs: List[str] = field(default_factory=list)
    varargs: Optional[str] = None
    varkw: Optional[str] = None
    defaults: Dict[str, Any] = field(default_factory=dict)


def get_function_interface(func: Union[FunctionType, MethodType]) -> FunctionInterface:
    sig = inspect.signature(func)
    interface = FunctionInterface()

    parameters = list(sig.parameters.items())

    # Detect if the function is a method defined in a class (by checking the qualname)
    qualname_parts = getattr(func, '__qualname__', '').split('.')
    if len(qualname_parts) > 1:
        # Likely a method defined inside a class -> skip the first parameter
        parameters = parameters[1:]

    for name, param in parameters:
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            interface.args.append(name)
        elif param.kind == param.VAR_POSITIONAL:
            interface.varargs = name
        elif param.kind == param.VAR_KEYWORD:
            interface.varkw = name
        elif param.kind == param.KEYWORD_ONLY:
            interface.kwonlyargs.append(name)

        if param.default is not param.empty:
            interface.defaults[name] = param.default

    return interface


def is_astroid_kwarg_entry(val):
    return isinstance(val, astroid.NodeNG) \
        or (isinstance(val, Sequence)
            and all(isinstance(ele, astroid.NodeNG) for ele in val))


def extract_call_arguments(call_node: astroid.Call, interface: FunctionInterface) -> Kwargs:
    result = {}

    # Handle positional arguments
    for i, arg_node in enumerate(call_node.args):
        if i < len(interface.args):
            result[interface.args[i]] = arg_node
        else:
            # Could be part of *args
            if interface.varargs:
                result.setdefault(interface.varargs, []).append(arg_node)
            else:
                # Too many positional arguments
                pass  # Optionally raise an error or warning

    # Handle keyword arguments
    for keyword in call_node.keywords:
        if keyword.arg is None:
            # This is a **kwargs usage: func(**some_dict)
            if interface.varkw:
                result.setdefault(interface.varkw, []).append(keyword.value)
        elif keyword.arg in interface.kwonlyargs or keyword.arg in interface.args:
            result[keyword.arg] = keyword.value
        else:
            # Possibly belongs to **kwargs
            if interface.varkw:
                result.setdefault(interface.varkw, []).append(keyword.value)

    # Handle default arguments
    for keyword, value in interface.defaults.items():
        if keyword in result:
            continue
        result[keyword] = value

    kwargs = Kwargs(result)

    return kwargs


def extract_call_arguments_from_node(node: astroid.Call) -> Kwargs:
    assert isinstance(node, astroid.Call), \
        f"Expected astroid.Call, got {type(node)}"
    func_id = get_function_id_from_call(node)
    func = import_object(func_id)
    func_interface = get_function_interface(func)
    kwargs = extract_call_arguments(node, func_interface)
    return kwargs


def is_constructor_call(call_node: astroid.Call) -> bool:
    """
    Returns True if `call_node` is a constructor call like `MyClass(...)`,
    False if it is a method call like `obj.method(...)`.
    """
    if not isinstance(call_node, astroid.Call):
        return False

    con_key = "_dille_is_constructor"
    if hasattr(call_node, con_key):
        is_constr = getattr(call_node, con_key)
        return is_constr

    func = call_node.func

    try:
        inferred = func.infer()
        inferred = next(inferred, None)
    except astroid.InferenceError:
        return False

    if inferred is None:
        return False

    is_constr = isinstance(inferred, astroid.ClassDef)
    setattr(call_node, "_dille_is_constructor", is_constr)
    return is_constr
