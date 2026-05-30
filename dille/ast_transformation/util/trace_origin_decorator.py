"""
Utility script that helps with tracing the "origin" (for lack of a better term)
of each node during AST transformation. Here, each node should refer back to the
node in the original AST.
"""

from collections.abc import Callable, Sequence
from functools import wraps
from typing import Union
from dataclasses import dataclass

import astroid.nodes as nodes

_NODE_ORIGINS: dict[int, "OriginDetails"] = dict()


@dataclass(frozen=True)
class OriginDetails:
    transform_name: str
    origin_node: nodes.NodeNG


def has_origin(node: nodes.NodeNG) -> bool:
    node_id = id(node)
    _has_trace = node_id in _NODE_ORIGINS
    return _has_trace


def get_origin(node: nodes.NodeNG) -> OriginDetails:
    if not has_origin(node):
        raise ValueError("Requesting trace for node that doesn't have one.")
    node_id = id(node)
    details = _NODE_ORIGINS[node_id]
    return details


def set_origin(node: nodes.NodeNG, details: OriginDetails):
    node_id = id(node)
    _NODE_ORIGINS[node_id] = details


def link_new_nodes_to_origin(func):
    """
    A decorator that creates a trace through AST transformations,
    such that nodes in the final iteration can be traced back to
    the respective node in the original implementation.
    """

    @wraps(func)
    def _link_new_nodes_to_origin(*args, **kwargs):
        result = _set_origin_wrapper(func=func, is_nested=True, *args, **kwargs)
        return result

    return _link_new_nodes_to_origin


def non_recursive_link_new_nodes_to_origin(func):
    @wraps(func)
    def _non_recursive_link_new_nodes_to_origin(*args, **kwargs):
        result = _set_origin_wrapper(func=func, is_nested=False, *args, **kwargs)
        return result

    return _non_recursive_link_new_nodes_to_origin


def transfer_origin_details(old_node: nodes.NodeNG, new_node: nodes.NodeNG, transform: Callable, is_nested: bool = True):
    transform_class = _get_transform_name(transform)
    origin_details = _get_origin_details(old_node, transform_class)
    _set_origin(transform_class, origin_details, is_nested, new_node)


def _set_origin_wrapper(*args, func: Callable, is_nested: bool, **kwargs):
    assert "node" in kwargs, 'Missing "node" argument.'
    new_nodes = func(*args, **kwargs)
    node = kwargs["node"]
    func_class = _get_transform_name(func)
    root_details = _get_origin_details(node, func_class)
    _set_origin(func_class, root_details, is_nested, new_nodes)
    return new_nodes


def _set_origin(
    transform_name: str,
    origin_details: OriginDetails,
    is_nested: bool,
    new_ast_nodes: Union[Sequence[nodes.NodeNG], nodes.NodeNG],
):
    _new_ast_nodes = new_ast_nodes if isinstance(new_ast_nodes, Sequence) else [new_ast_nodes]
    for ast_node in _new_ast_nodes:
        if ast_node is None:
            continue
        if not has_origin(ast_node) or get_origin(ast_node).transform_name == transform_name:
            set_origin(ast_node, origin_details)
        if is_nested:
            _recursively_apply_origin(ast_node, origin_details, transform_name)


def _get_transform_name(func: Callable):
    func_class = func.__qualname__.split(".")[-2]
    return func_class


def _get_origin_details(node: nodes.NodeNG, transform_name: str) -> OriginDetails:
    if has_origin(node):
        details = get_origin(node)
    else:
        details = OriginDetails(transform_name, node)
    return details


def _recursively_apply_origin(node: nodes.NodeNG, origin_details: OriginDetails, transform_name: str):
    # TODO: Is it possible to rewrite this without passing transform_name?
    if not has_origin(node) or get_origin(node).transform_name == transform_name:
        set_origin(node, origin_details)
        for child_node in node.get_children():
            _recursively_apply_origin(child_node, origin_details, transform_name)
