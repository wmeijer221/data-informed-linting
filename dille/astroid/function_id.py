from collections.abc import Sequence, Mapping
import importlib
import inspect
import itertools

import astroid

from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.astroid.internal_to_public_alias_mapping import map_to_public_alias


def get_expr_module(expr: astroid.Expr) -> astroid.Module:
    current = expr
    while not isinstance(current, astroid.Module):
        current = current.parent
    return current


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




def _transform_function_call_into_full_return_type_name(global_root: astroid.Call) -> str:
    # TODO: Resolve whatever this is. This surely can't be right.
    func_id = get_function_id_from_call(global_root)
    splt = func_id.split(".")
    modname = ".".join(splt[:-1])
    fun_name = splt[-1]

    # We import the function to get all its possible return types
    # from its signature.
    modname = map_to_public_alias(modname)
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
    imp_froms = [ele for ele in ast.body if isinstance(ele, (astroid.ImportFrom))]

    # We find the imports that relate to ANY of the possible return types.
    my_imp = [
        (ele, ele2) for ele, ele2 in itertools.product(imp_froms, opts) if any(ele2 in ele3 for ele3 in ele.names)
    ]

    if len(my_imp) != 1:
        raise DilleNotImplementedError("Choose between multiple possible types when identifying return types", my_imp)

    # If there is only one, we select that to construct the return type name.
    my_imp = my_imp[0]
    root_name = f"{my_imp[0].modname}.{my_imp[1]}"
    return root_name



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
        raise ValueError("Provided astroid.Call.func object is not astroid.Attribute or astroid.Name")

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
        if global_root.lineno >= call_node.lineno:
            global_root = None
        # NOTE: I assume this is an assign with a call as the value, not an import. This is completely unreasonable.
        if isinstance(global_root, astroid.AssignName):
            global_root = global_root.parent.value
            if is_constructor_call(global_root):
                root_name = get_function_id_from_call(global_root, _globals)
            elif isinstance(global_root, astroid.Call):
                root_name = _transform_function_call_into_full_return_type_name(global_root)
            else:
                raise DilleNotImplementedError("Extract call name type", global_root)

            parts = parts[1:]
            parts.insert(0, root_name)

    full_name = ".".join(parts)

    if cache_result:
        setattr(call_node, name_key, full_name)

    return full_name


def get_function_id_from_func(func: astroid.NodeNG) -> Sequence[str]:
    parts = list()
    current = func
    while isinstance(current, astroid.Attribute):
        parts.insert(0, current.attrname)
        current = current.expr
    if isinstance(current, astroid.Name):
        parts.insert(0, current.name)
    return parts
