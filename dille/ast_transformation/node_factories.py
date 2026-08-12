from typing import Any, List, Tuple, Optional

import astroid.nodes as nodes
from astroid.const import Context


def build_tuple(parent: nodes.NodeNG) -> nodes.Tuple:
    node = nodes.Tuple(parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_dict(parent: nodes.NodeNG) -> nodes.Dict:
    node = nodes.Dict(parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_const(parent: nodes.NodeNG, value: Any) -> nodes.Const:
    kind = 'u' if isinstance(value, str) else None
    node = nodes.Const(value=value, parent=parent, kind=kind)
    return node


def build_empty_node(parent: nodes.NodeNG) -> nodes.EmptyNode:
    node = nodes.EmptyNode(parent=parent)
    return node


def build_name(parent: nodes.NodeNG, value: str) -> nodes.Name:
    node = nodes.Name(name=value, parent=parent, lineno=None, col_offset=None,
                      end_lineno=None, end_col_offset=None)  # type: ignore
    return node


def build_assign_name(parent: nodes.NodeNG, value: str) -> nodes.AssignName:
    node = nodes.AssignName(
        name=value, parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None  # type: ignore
    )
    return node


def build_assign(parent: nodes.NodeNG) -> nodes.Assign:
    node = nodes.Assign(parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_keyword(parent: nodes.NodeNG, arg: str | None) -> nodes.Keyword:
    node = nodes.Keyword(parent=parent, arg=arg, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_import(parent: nodes.NodeNG, names: List[Tuple[str, str | None]]) -> nodes.Import:
    node = nodes.Import(names=names, parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_attribute(parent: nodes.NodeNG, attrname: str) -> nodes.Attribute:
    node = nodes.Attribute(
        attrname=attrname, parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None  # type: ignore
    )
    return node


def build_assign_attr(parent: nodes.NodeNG, attrname: str) -> nodes.AssignAttr:
    node = nodes.AssignAttr(
        attrname=attrname, parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None  # type: ignore
    )
    return node


def build_subscript(parent: nodes.NodeNG, ctx: Optional[Context] = None) -> nodes.Subscript:
    node = nodes.Subscript(
        ctx=ctx, parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None  # type: ignore
    )
    return node


def build_pass(parent: nodes.NodeNG) -> nodes.Pass:
    node = nodes.Pass(parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_call(parent: nodes.NodeNG) -> nodes.Call:
    node = nodes.Call(parent=parent, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
    return node


def build_list(parent: nodes.NodeNG) -> nodes.List:
    node = nodes.List(parent=parent)
    return node
