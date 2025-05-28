import importlib
from typing import Callable


def load_function_from_name(function_name: str) -> Callable:
    """Load a function from a string specification (module.function_name)"""
    try:
        module_path, func_name = function_name.rsplit(".", 1)

        module = importlib.import_module(module_path)
        function = getattr(module, func_name)
        if not isinstance(function, Callable):
            raise ValueError(f"Function {func_name} is not callable")
        # TODO: Add better type checking?
        # To ensure the loaded method has the expected signature?
        return function
    except Exception as e:
        raise NotImplementedError(e)





