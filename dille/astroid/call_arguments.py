import astroid

from dille.astroid.function_id import get_function_id_from_call
from dille.astroid.function_interface import FunctionInterface, get_function_interface
from dille.astroid.kwargs import Kwargs, Kwarg
from dille.util.dynamic_imports import import_object
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


def extract_call_arguments(  # noqa: C901
    call_node: astroid.Call, interface: FunctionInterface, set_defaults: bool
) -> Kwargs:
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
        if not isinstance(int_self, astroid.Attribute):
            raise DilleNotImplementedError(
                "Extract self argument type", int_self)
        int_self = int_self.expr
        result[interface.self] = Kwarg(int_self)

    kwargs = Kwargs(result)

    return kwargs


def extract_call_arguments_from_node(node: astroid.Call, set_defaults: bool = True) -> Kwargs:
    assert isinstance(
        node, astroid.Call), "Expected astroid.Call, got {type(node)}"
    func_id = get_function_id_from_call(node)
    func = import_object(func_id)
    func_interface = get_function_interface(func)
    kwargs = extract_call_arguments(node, func_interface, set_defaults)
    return kwargs
