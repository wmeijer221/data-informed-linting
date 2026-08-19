import importlib
import importlib.util
import inspect
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, List, Type


def import_method(dotted_path: str) -> Callable:
    """
    Wrapper method of `import_object` that asserts the loaded object
    is a Callable object.
    """
    method = import_object(dotted_path)
    assert isinstance(method, Callable), type(method)
    return method


@cache
def import_object(dotted_path: str) -> ModuleType | Any:
    """
    Imports an object without assuming what parts are modules and are entities
    inside that module; i.e., it is able to load a class from some module, and
    then load a particular method within that class.
    """
    parts = dotted_path.split(".")

    # Try progressively longer module names from left to right
    for i in range(len(parts), 0, -1):
        module_path = ".".join(parts[:i])
        try:
            module = importlib.import_module(module_path)
            attr_path = parts[i:]
            break
        except ImportError:
            continue
    else:
        # This typically means that the used component is not imported
        # correctly in the script. When they run the script, it probably
        # raises a NameError.
        raise ImportError(f"Could not import any module from '{dotted_path}'")

    # Resolve remaining attributes (e.g., class names, methods)
    obj = module
    for attr in attr_path:
        try:
            obj = getattr(obj, attr)
        except AttributeError as ex:
            raise ImportError(f"Attribute '{attr}' not found in '{obj}'") from ex

    return obj


def load_subclasses_from_folder[T](folder_path: str | Path, base_class: Type[T]) -> List[Type[T]]:
    """
    Dynamically imports all .py files in a local directory path
    and returns subclasses of `base_class`.
    """
    folder = Path(folder_path)
    found_classes = set()

    for file_path in folder.rglob("*.py"):
        # Skip __init__.py files
        if file_path.name.startswith("__"):
            continue

        # Create a unique module name for the file
        module_name = file_path.stem

        # Load the module directly from its file path
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        if spec is None or spec.loader is None:
            continue

        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)

            # Find matching subclasses inside the loaded file
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, base_class) and obj is not base_class:
                    found_classes.add(obj)

        except Exception as e:
            print(f"Failed to load module from {file_path}: {e}")

    return list(found_classes)
