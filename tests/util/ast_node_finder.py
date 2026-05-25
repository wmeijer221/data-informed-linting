from typing import List, Generator
from collections.abc import Sequence, Callable
from functools import partial

from astroid.nodes import NodeNG


def find_node(nodes: Sequence[NodeNG], is_included_filter: Callable[[NodeNG], bool], enter_body: bool = True) -> NodeNG:
    nodes_gen = _find_nodes(nodes, is_included_filter, enter_body)
    node = next(nodes_gen)
    return node


def find_k_nodes(
    nodes: Sequence[NodeNG], k: int, is_included_filter: Callable[[NodeNG], bool], enter_body: bool = True
) -> List[NodeNG]:
    nodes_gen = _find_nodes(nodes, is_included_filter, enter_body)
    nodes = list(nodes_gen)
    if len(nodes) != k:
        raise ValueError(f"Expected {k} elements but received {len(nodes)}.")
    return nodes


def _find_nodes(
    nodes: Sequence[NodeNG], is_included_filter: Callable[[NodeNG], bool], enter_body: bool
) -> Generator[NodeNG, None, None]:
    for node in nodes:
        if enter_body and hasattr(node, "body"):
            body = getattr(node, "body")
            yield from _find_nodes(body, is_included_filter, enter_body)
        elif is_included_filter(node):
            yield node


def string_match(search_string: str) -> Callable[[NodeNG], bool]:
    """Helper method to find nodes based on a substring match.
    Returns the module, level statement."""
    _param_is_sought_string = partial(_is_sought_string, search_string=search_string)
    return _param_is_sought_string


def _is_sought_string(node: NodeNG, search_string: str) -> bool:
    line = node.as_string()
    is_sought_string = search_string in line
    return is_sought_string
