
import astroid


def stringify(node: astroid.NodeNG) -> str:
    s_node = " ".join(ele.strip() for ele in str(node).split('\n'))
    s_node = f'<{s_node}, ({node.lineno}, {node.col_offset})>'
    return s_node
