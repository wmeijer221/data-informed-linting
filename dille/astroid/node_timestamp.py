import astroid


def get_timestamp_from(node: astroid.NodeNG) -> int:
    # TODO: This is a very course timestep and causes issues when comparing separate statements on the same line.
    timestamp = node.lineno
    return timestamp
