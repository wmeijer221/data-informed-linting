from collections.abc import Sequence

import astroid


def run_all_assignments(checker, nodes: Sequence[astroid.NodeNG]):
    # TODO: This does not support anything beyond a regular assignment.
    for node in nodes:
        if isinstance(node, astroid.Assign):
            checker.visit_assign(node)


def visit_nodes(checker, nodes: Sequence[astroid.NodeNG], max_idx: int = -1):
    """Visits all nodes in the given sequence."""
    # TODO: This should use the `CheckerTestCase`'s `walk` method instead.
    for idx, node in enumerate(nodes):
        if max_idx >= 0 and idx > max_idx:
            break
        if isinstance(node, astroid.Call):
            checker.visit_call(node)
        elif isinstance(node, astroid.Return):
            checker.visit_return(node)
        elif isinstance(node, astroid.Assign):
            checker.visit_assign(node)
        elif isinstance(node, astroid.Expr):
            checker.visit_expr(node)
