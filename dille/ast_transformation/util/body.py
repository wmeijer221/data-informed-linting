from typing import Tuple

import astroid.nodes as nodes

from dille.ast_transformation.types import NodeWithBody, AssignmentLike


def get_body_and_root_statement(node: nodes.NodeNG) -> Tuple[NodeWithBody, nodes.NodeNG]:
    assert node.parent is not None
    node_with_body = node.parent
    current = node
    # We go up until we find the node of which we're inside the body code.
    while not isinstance(node_with_body, NodeWithBody):
        assert node_with_body is not None
        current = node_with_body
        node_with_body = node_with_body.parent
    return node_with_body, current


def get_body_and_root_statement_through_assignmentlike(node: nodes.NodeNG) -> Tuple[NodeWithBody, nodes.NodeNG]:
    # Gets body in which we inject new statements.
    assert node.parent is not None
    statement_root = node.parent
    while not isinstance(statement_root, AssignmentLike):
        assert statement_root.parent is not None
        statement_root = statement_root.parent
    assert isinstance(statement_root.parent, NodeWithBody)
    node_with_body = statement_root.parent
    return node_with_body, statement_root
