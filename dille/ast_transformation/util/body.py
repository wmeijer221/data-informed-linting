from collections.abc import Iterable
from typing import TypeAlias, Union, Tuple

import astroid.nodes as nodes

NodeWithBody: TypeAlias = Union[
    nodes.Module,
    nodes.FunctionDef,
    nodes.ClassDef,
    nodes.If,
    nodes.For,
    nodes.While,
    nodes.Try,
    nodes.TryStar,
    nodes.With,
]
AssignmentLike: TypeAlias = Union[nodes.Assign, nodes.AnnAssign, nodes.AugAssign, nodes.Expr]


def inject_into_body(node_with_body: NodeWithBody, start_statement: nodes.NodeNG, new_statements: Iterable[nodes.NodeNG]):
    """Injects statements into the body of the specified object, after the specified root node."""
    # Figure out where to put it.
    if isinstance(node_with_body, nodes.If) and start_statement not in node_with_body.body:
        body = node_with_body.orelse
    else:
        body = node_with_body.body
    # Inject statements.
    start_idx = body.index(start_statement)
    # Don't try to add something like the following, it
    # doesn't work as it's automatically overwritten by
    # astroid later on.
    # if remove_start_statement:
    #     stub = build_empty_node(parent=node_with_body)
    #     body[start_idx] = stub
    start_idx += 1
    for idx, stmt in enumerate(new_statements, start=start_idx):
        body.insert(idx, stmt)
        stmt.parent = node_with_body


# def get_body_and_root_statement(node: nodes.NodeNG) -> Tuple[NodeWithBody, nodes.NodeNG]:
#     assert node.parent is not None
#     node_with_body = node.parent
#     current = node
#     # We go up until we find the node of which we're inside the body code.
#     while not isinstance(node_with_body, NodeWithBody) or current not in node_with_body.body:
#         assert node_with_body is not None
#         current = node_with_body
#         node_with_body = node_with_body.parent
#     return node_with_body, current


def get_body_and_root_statement(node: nodes.NodeNG) -> Tuple[NodeWithBody, nodes.NodeNG]:
    # Gets body in which we inject new statements.
    assert node.parent is not None
    statement_root = node.parent
    while not isinstance(statement_root, AssignmentLike):
        assert statement_root.parent is not None
        statement_root = statement_root.parent
    assert isinstance(statement_root.parent, NodeWithBody)
    node_with_body = statement_root.parent
    return node_with_body, statement_root
