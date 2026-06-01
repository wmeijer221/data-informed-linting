"""
Utility script that helps with tracing the identity of AST nodes during trasnformations,
where the identity is equal to the current node's corresponding node in the untransformed
AST.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, TypeVar, Optional

import astroid.nodes as nodes

TNodeNG = TypeVar("TNodeNG", bound=nodes.NodeNG)


_NODE_IDENTITIES: dict[int, "NodeIdentity"] = dict()


@dataclass(frozen=True, kw_only=True)
class NodeIdentity:
    transform_name: str
    node_type_name: str
    lineno: Optional[int]
    col_offset: Optional[int]
    end_lineno: Optional[int]
    end_col_offset: Optional[int]


def has_identity(node: nodes.NodeNG) -> bool:
    node_id = id(node)
    _has_trace = node_id in _NODE_IDENTITIES
    return _has_trace


def get_identity(node: nodes.NodeNG) -> NodeIdentity:
    if not has_identity(node):
        raise ValueError("Requesting trace for node that doesn't have one.")
    node_id = id(node)
    details = _NODE_IDENTITIES[node_id]
    return details


def set_identity(node: nodes.NodeNG, details: NodeIdentity):
    node_id = id(node)
    _NODE_IDENTITIES[node_id] = details
    setattr(node, "__dille_origin_details", details)


def transfer_identity(old_node: nodes.NodeNG, new_node: nodes.NodeNG):
    if has_identity(old_node):
        details = get_identity(old_node)
        set_identity(new_node, details)


def safe_deepcopy(node: TNodeNG) -> TNodeNG:
    """
    Utility method that performs a copy one NodeNG
    without causing an infinite recursion problem,
    and while preserving the identity of the node.
    """
    # NOTE: Don't ever try to by lazy and replace this with
    # node.as_string(); that turns everything into an
    # astroid.nodes.Module object, which is useless.
    memo: Dict[int, object] = {id(node.parent): node.parent}
    node_copy = deepcopy(node, memo)
    __transfer_tree_details(node, node_copy)
    return node_copy


def __transfer_tree_details(old_node: nodes.NodeNG, new_node: nodes.NodeNG):
    transfer_identity(old_node, new_node)
    for old_child, new_child in zip(old_node.get_children(), new_node.get_children()):
        __transfer_tree_details(old_child, new_child)
