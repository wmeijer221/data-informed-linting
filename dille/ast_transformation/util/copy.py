from astroid.nodes import NodeNG
from copy import deepcopy


def safe_deepcopy(node: NodeNG) -> NodeNG:
    """
    Utility method that performs a copy one NodeNG
    without causing an infinite recursion problem.
    """
    # NOTE: Don't ever try to by lazy and replace this with
    # node.as_string(); that turns everything into an
    # astroid.nodes.Module object, which is useless.
    memo = {id(node.parent): node.parent}
    node_copy = deepcopy(node, memo)
    return node_copy
