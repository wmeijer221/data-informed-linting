import importlib


def import_object(dotted_path: str):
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
        raise ImportError(f"Could not import any module from '{dotted_path}'")

    # Resolve remaining attributes (e.g., class names, methods)
    obj = module
    for attr in attr_path:
        try:
            obj = getattr(obj, attr)
        except AttributeError:
            raise ImportError(f"Attribute '{attr}' not found in '{obj}'")

    return obj
