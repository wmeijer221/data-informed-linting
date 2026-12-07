import astroid.nodes as nodes


def get_timestamp_from(node: nodes.NodeNG) -> int:
    # NOTE: Line numbers are a coarse timestamp, but statements don't share a line after preprocessing.
    timestamp = node.lineno
    if timestamp is None:
        raise TypeError("Timestamp cannot be None")
    return timestamp


def get_root_timestamp(node: nodes.NodeNG) -> int:
    """
    Helper method that returns the statement that exists at
    the module level of which the provided node is part.
    """

    current = node
    timestamp = get_timestamp_from(current)
    while current is not None and not isinstance(current, nodes.Module):
        timestamp = get_timestamp_from(current)
        current = current.parent
    return timestamp


def get_statement_timestamp(node: nodes.NodeNG) -> int:
    """
    Returns the timestamp of the innermost statement that `node` is part of, such as an assignment in the body of a loop.
    Unlike the timestamp of `node` itself, it precedes every line of a statement that spans several lines (e.g.,
    `a = \\n f(a)`), so that a name that the statement uses isn't resolved to the statement's own assignment.
    """
    statement = node.statement()
    timestamp = get_timestamp_from(statement)
    return timestamp
