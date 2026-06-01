from typing import Tuple

import astroid.nodes as nodes

from dille.ast_transformation.types import NodeWithBody


class NameGenerator:
    def __init__(self, *, format: str, counter_start: int = 0):
        self.__name_format = format
        self.__counter = counter_start
        assert self.__counter >= 0, "counter cannot be negative"
        self._verify_format()

    def _verify_format(self):
        self.get_next_name()

    def get_next_name(self) -> str:
        next_name = self.__name_format.format(value=self.__counter)
        self.__counter += 1
        return next_name


def get_body_and_root_statement(node: nodes.NodeNG) -> Tuple[NodeWithBody, nodes.NodeNG]:
    assert node.parent is not None
    node_with_body = node.parent
    current = node
    # We go up until we find the node of which we're inside the body code.
    while (
        not isinstance(node_with_body, NodeWithBody)
        or (
            current not in node_with_body.body
            and (
                not isinstance(node_with_body, nodes.If)
                or current not in node_with_body.orelse
            )
        )
    ):
        assert node_with_body is not None
        current = node_with_body
        node_with_body = node_with_body.parent
    return node_with_body, current
