from functools import wraps

import ast

ROOT_KEY = "__dille_ast_transform_source"

LOC_ATTRIBUTES = ["col_offset", "end_col_offset", "lineno", "end_lineno"]


def to_root_details(node: ast.AST, func_class: str) -> dict:
    details = dict()
    for attribute in LOC_ATTRIBUTES:
        details[attribute] = getattr(node, attribute, None)
    details["ast_transformer"] = func_class
    return details

def get_func_class(func):
    func_class = func.__qualname__.split(".")[-2]
    return func_class

def _recursively_apply_trace(node: ast.AST, root: ast.AST, func_class: str):
    if (
        not hasattr(node, ROOT_KEY)
        or getattr(node, ROOT_KEY)["ast_transformer"] == func_class
    ):
        setattr(node, ROOT_KEY, root)
        for child in ast.iter_child_nodes(node):
            _recursively_apply_trace(child, root, func_class)


def trace_new_nodes(func):
    """
    A decorator that creates a trace through AST transformations,
    such that nodes in the final iteration can be traced back to
    the respective node in the original implementation.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        passed_nodes = [arg for arg in args if isinstance(arg, ast.AST)]
        assert len(passed_nodes) > 0
        node = passed_nodes[0]
        func_class = get_func_class(func)
        root = (
            node.__getattribute__(ROOT_KEY)
            if hasattr(node, ROOT_KEY)
            else to_root_details(node, func_class)
        )
        new_nodes = func(*args, **kwargs)
        _new_nodes = new_nodes if isinstance(new_nodes, list) else [new_nodes]
        for ele in _new_nodes:
            if ele is None:
                continue
            _recursively_apply_trace(ele, root, func_class)

        return new_nodes

    return wrapper


def non_recursive_trace_new_nodes(func):

    @wraps(func)
    def wrapper(*args, **kwargs):
        passed_nodes = [arg for arg in args if isinstance(arg, ast.AST)]
        assert len(passed_nodes) > 0
        node = passed_nodes[0]
        func_class = get_func_class(func)
        root = to_root_details(node, func_class)
        new_nodes = func(*args, **kwargs)
        _new_nodes = new_nodes if isinstance(new_nodes, list) else [new_nodes]
        for ele in _new_nodes:
            if ele is None:
                continue
            if (
                not hasattr(node, ROOT_KEY)
                or getattr(node, ROOT_KEY)["ast_transformer"] == func_class
            ):
                setattr(node, ROOT_KEY, root)
        return new_nodes

    return wrapper