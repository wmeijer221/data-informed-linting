import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class FunctionInterface:
    args: List[str] = field(default_factory=list)
    kwonlyargs: List[str] = field(default_factory=list)
    varargs: Optional[str] = None
    varkw: Optional[str] = None
    defaults: Dict[str, Any] = field(default_factory=dict)
    self: Optional[str] = None


def get_function_interface(func) -> FunctionInterface:
    """
    Returns the specified function's interface. Raises an exception
    if you didn't specify a function.
    """
    # TODO: This raises `ValueError('no signature found for builtin <built-in function array>')` when
    # using built-in methods; for example, when using `np.array`. Try looking into alternatives for
    # `inspect.signature`
    assert isinstance(func, Callable), type(func)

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
