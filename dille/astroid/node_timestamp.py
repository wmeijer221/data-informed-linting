import astroid


def get_timestamp_from(node: astroid.NodeNG) -> int:
    # TODO: This is a very course timestep and causes issues when comparing separate statements on the same line.
    # This is no longer a real risk, though, as we preprocess the scripts.
    timestamp = node.lineno
    return timestamp
