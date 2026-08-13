from astroid import nodes


def get_semantic_node_id(node: nodes.NodeNG) -> str:
    """
    Generates a semantic unique ID for the specified node.

    :param node: The node for which you want the semantic ID.
    :type node: astroid.nodes.NodeNG
    :return: semantic ID for the specified node.
    :rtype: str
    """

    s = f"{type(node).__name__}({node.lineno}:{node.end_lineno},{node.col_offset}:{node.end_col_offset})"

    if isinstance(node, nodes.Name):
        suffix = node.name
    elif isinstance(node, nodes.AssignName):
        suffix = node.name
    elif isinstance(node, nodes.Call):
        if isinstance(node.func, nodes.Name):
            suffix = node.func.name
        elif isinstance(node.func, nodes.Attribute):
            suffix = node.func.attrname
        else:
            raise ValueError(f"Unexpected type {type(node)}")
    else:
        suffix = None

    if suffix is not None:
        s = f'{s} "{suffix}"'

    return s
