from copy import copy
from functools import wraps

import astroid.nodes as nodes


ROOT_KEY = "__dille_ast_transform_source"

TRANS_KEY = "transformer_class"
SOURCE_KEY = "source_node_copy"


def trace_new_nodes(func):
    """
    A decorator that creates a trace through AST transformations,
    such that nodes in the final iteration can be traced back to
    the respective node in the original implementation.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        result = _wrap_nodes(func=func, is_nested=True, *args, **kwargs)
        return result

    return wrapper


def non_recursive_trace_new_nodes(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        result = _wrap_nodes(func=func, is_nested=False, *args, **kwargs)
        return result

    return wrapper

def set_trace(old_node, new_node, func, is_nested: bool = True):
    func_class = _get_func_class(func)
    root_details = _to_root_details(old_node, func_class)
    _set_traces(func_class, root_details, is_nested, new_node)

def _wrap_nodes(*args, func, is_nested: bool, **kwargs):
    assert "node" in kwargs, 'Missing "node" argument.'
    node = kwargs["node"]
    func_class = _get_func_class(func)
    root_details = _to_root_details(node, func_class)
    new_nodes = func(*args, **kwargs)
    _set_traces(func_class, root_details, is_nested, new_nodes)
    return new_nodes


def _set_traces(func_class, root_details, is_nested, new_nodes):
    _new_nodes = new_nodes if isinstance(new_nodes, list) else [new_nodes]
    for ele in _new_nodes:
        if ele is None:
            continue
        if not hasattr(ele, ROOT_KEY) or getattr(ele, ROOT_KEY)[TRANS_KEY] == func_class:
            setattr(ele, ROOT_KEY, root_details)
        if is_nested:
            _recursively_apply_trace(ele, root_details, func_class)


def _get_func_class(func):
    func_class = func.__qualname__.split(".")[-2]
    return func_class


def _to_root_details(node: nodes.NodeNG, func_class: str) -> dict:
    LOC_ATTRIBUTES = ["col_offset", "end_col_offset", "lineno", "end_lineno"]
    details = {TRANS_KEY: func_class}
    for attr in LOC_ATTRIBUTES:
        if hasattr(node, attr):
            details[attr] = getattr(node, attr)
    return details


def _recursively_apply_trace(node: nodes.NodeNG, root_details: dict, func_class: str):
    if not hasattr(node, ROOT_KEY) or getattr(node, ROOT_KEY)[TRANS_KEY] == func_class:
        setattr(node, ROOT_KEY, root_details)
        for child in node.get_children():
            _recursively_apply_trace(child, root_details, func_class)
