"""
Utility script that helps with tracing the "origin" (for lack of a better term)
of each node during AST transformation. Here, each node should refer back to the
node in the original AST.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, TypeVar,  Optional

import astroid.nodes as nodes


TNodeNG = TypeVar("TNodeNG", bound=nodes.NodeNG)


_NODE_ORIGINS: dict[int, "OriginDetails"] = dict()


@dataclass(frozen=True)
class OriginDetails:
    transform_name: str
    node_type_name: str
    lineno: Optional[int]
    col_offset: Optional[int]
    end_lineno: Optional[int]
    end_col_offset: Optional[int]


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
    setattr(node, '__dille_origin_details', details)


def transfer_origin_details(old_node: nodes.NodeNG, new_node: nodes.NodeNG):
    if has_origin(old_node):
        details = get_origin(old_node)
        set_origin(new_node, details)


def safe_deepcopy(node: TNodeNG) -> TNodeNG:
    """
    Utility method that performs a copy one NodeNG
    without causing an infinite recursion problem.
    """
    # NOTE: Don't ever try to by lazy and replace this with
    # node.as_string(); that turns everything into an
    # astroid.nodes.Module object, which is useless.
    memo: Dict[int, object] = {id(node.parent): node.parent}
    node_copy = deepcopy(node, memo)
    __transfer_tree_details(node, node_copy)
    return node_copy


def __transfer_tree_details(old_node: nodes.NodeNG, new_node: nodes.NodeNG):
    transfer_origin_details(old_node, new_node)
    for old_child, new_child in zip(old_node.get_children(), new_node.get_children()):
        __transfer_tree_details(old_child, new_child)
