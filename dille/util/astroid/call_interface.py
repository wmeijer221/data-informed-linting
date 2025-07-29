from collections.abc import Sequence, Mapping
from dataclasses import dataclass, field
import importlib
import inspect
import itertools
from types import FunctionType, MethodType
from typing import Union, List, Optional, Dict, Any

import astroid

from dille.util.dynamic_imports import import_object
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


@dataclass
class Kwarg:
    value: Any
    is_default: bool = False


KwargMapping = Mapping[str, Kwarg | Sequence[Kwarg]]


class Kwargs:
    def __init__(self, kwargs: KwargMapping):
        self._kwargs = kwargs
        assert all(isinstance(key, str)
                   for key in kwargs.keys()), "kwargs must be string indexed"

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


@dataclass
class FunctionInterface:
    args: List[str] = field(default_factory=list)
    kwonlyargs: List[str] = field(default_factory=list)
    varargs: Optional[str] = None
    varkw: Optional[str] = None
    defaults: Dict[str, Any] = field(default_factory=dict)
    self: Optional[str] = None


def get_function_interface(func: Union[FunctionType, MethodType]) -> FunctionInterface:
    sig = inspect.signature(func)
    interface = FunctionInterface()

    parameters = list(sig.parameters.items())

    # Detect if the function is a method defined in a class (by checking the qualname)
    qualname_parts = getattr(func, "__qualname__", "").split(".")
    if len(qualname_parts) > 1:
        # Likely a method defined inside a class -> skip the first parameter
        # TODO: The alternative is that it's a function inside a function, but we'll ignore that for now.
        interface.self = parameters[0][0]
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
    return isinstance(val, astroid.NodeNG) or (
        isinstance(val, Sequence) and all(
            isinstance(ele, astroid.NodeNG) for ele in val)
    )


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


def get_function_id_from_call(  # noqa: C901
    call_node: astroid.Call,
    _globals: "Mapping[str, Sequence[astroid.Expr]] | None" = None,
    search_globals: bool = True,
    cache_result: bool = True,
) -> str:
    """Retrieves the full name of a function."""
    # TODO: Do something with imports in globals to resolve aliases.

    if not isinstance(call_node, astroid.Call):
        raise ValueError("The provided node is not an astroid.Call object.")

    # Uses cached results if possible.
    name_key = "_dille_full_name"
    if cache_result:
        full_name = getattr(call_node, name_key, None)
        if full_name:
            return full_name

    func = call_node.func
    if not isinstance(func, (astroid.Attribute, astroid.Name)):
        raise ValueError(
            "Provided astroid.Call.func object is not astroid.Attribute or astroid.Name")

    # Resolves attributes until name is found.
    parts = get_function_id_from_func(func)

    # Loads globals if necessary/wanted
    if _globals is None and search_globals:
        module = get_expr_module(call_node)
        # TODO: This should probably not be called globals, nor should it only consider globals
        # (think about function scope etc.)
        _globals = module.globals

    # Resolves the root using globals (e.g., when its an imported call or a call on an object).
    root = parts[0]
    if _globals is not None and root in _globals:
        # NOTE: I assume there's only one related global; not sure in what cases there would be multiple, though.
        global_root = _globals[root][0]
        # NOTE: I assume this is an assign with a call as the value, not an import. This is completely unreasonable.
        if isinstance(global_root, astroid.AssignName):
            global_root = global_root.parent.value
            if is_constructor_call(global_root):
                root_name = get_function_id_from_call(global_root, _globals)
            elif isinstance(global_root, astroid.Call):
                root_name = _transform_function_call_into_full_return_type_name(
                    global_root)
            else:
                raise DilleNotImplementedError(
                    "Extract call name type", global_root)

            parts = parts[1:]
            parts.insert(0, root_name)

    full_name = ".".join(parts)

    if cache_result:
        setattr(call_node, name_key, full_name)

    return full_name


def get_function_id_from_func(func: astroid.NodeNG) -> Sequence[str]:
    parts = []
    current = func
    while isinstance(current, astroid.Attribute):
        parts.insert(0, current.attrname)
        current = current.expr
    if isinstance(current, astroid.Name):
        parts.insert(0, current.name)
    return parts


def get_expr_module(expr: astroid.Expr) -> astroid.Module:
    current = expr
    while not isinstance(current, astroid.Module):
        current = current.parent
    return current


def _transform_function_call_into_full_return_type_name(global_root: astroid.Call) -> str:
    # TODO: Resolve whatever this is. This surely can't be right.
    func_id = get_function_id_from_call(global_root)
    splt = func_id.split(".")
    modname = ".".join(splt[:-1])
    fun_name = splt[-1]

    # We import the function to get all its possible return types
    # from its signature.
    mod = importlib.import_module(modname)
    fun = getattr(mod, fun_name)
    ann = inspect.signature(fun)
    ret_type = ann.return_annotation
    opts = [ele.strip() for ele in ret_type.split("|")]

    # We load the file associated with the function,
    # and extract its imports.
    file = inspect.getfile(fun)
    with open(file, "r") as import_file:
        ast = astroid.parse(import_file.read())
    imp_froms = [ele for ele in ast.body if isinstance(
        ele, (astroid.ImportFrom))]

    # We find the imports that relate to ANY of the possible return types.
    my_imp = [
        (ele, ele2) for ele, ele2 in itertools.product(imp_froms, opts) if any(ele2 in ele3 for ele3 in ele.names)
    ]

    if len(my_imp) != 1:
        raise DilleNotImplementedError(
            "Choose between multiple possible types when identifying return types", my_imp)

    # If there is only one, we select that to construct the return type name.
    my_imp = my_imp[0]
    root_name = f"{my_imp[0].modname}.{my_imp[1]}"
    return root_name
