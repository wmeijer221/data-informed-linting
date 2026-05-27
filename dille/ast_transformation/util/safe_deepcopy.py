from copy import deepcopy
from typing import Dict, TypeVar
from functools import lru_cache

from dille.ast_transformation.util.trace_origin_decorator import has_origin, get_origin

from astroid.nodes import NodeNG

TNodeNG = TypeVar("TNodeNG", bound=NodeNG)


@lru_cache
def safe_deepcopy(node: TNodeNG) -> TNodeNG:
    """
    Utility method that performs a copy one NodeNG
    without causing an infinite recursion problem.
    Results are cached.
    """
    node_copy = uncached_safe_deepcopy(node)
    return node_copy


def uncached_safe_deepcopy(node: TNodeNG) -> TNodeNG:
    """
    Utility method that performs a copy one NodeNG
    without causing an infinite recursion problem.
    Results are cached.
    """
    # NOTE: Don't ever try to by lazy and replace this with
    # node.as_string(); that turns everything into an
    # astroid.nodes.Module object, which is useless.
    memo: Dict[int, object] = {id(node.parent): node.parent}
    if has_origin(node):
        trace = get_origin(node)
        id_ = id(trace)
        memo[id_] = trace
    node_copy = deepcopy(node, memo)
    return node_copy
