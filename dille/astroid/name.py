from collections.abc import Generator
from typing import Tuple

import astroid.nodes as nodes

from dille.exceptions.dille_not_implemented import DilleNotImplementedError

# TODO: Rename this file to something that's less generic and actually makes sense.

SUBSCRIPT_NAME_FORMAT = "[{}]"

NameType = nodes.Subscript | nodes.Name | nodes.AssignName | nodes.AssignAttr | nodes.Attribute


def _get_named_object(node: NameType) -> Generator[str, None, None]:
    """Helper method to get the full named object."""
    match (type(node)):
        case nodes.Subscript:
            if not isinstance(node.slice, nodes.Const):
                raise DilleNotImplementedError("Cannot build name with slice", node.slice)
            keys = resolve_named_object(node.value)
            yield from keys
            yield format_as_subscript(node.slice.value)
        case nodes.Attribute | nodes.AssignAttr:
            keys = resolve_named_object(node.expr)
            yield from keys
            yield node.attrname
        case nodes.Name | nodes.AssignName:
            yield node.name
        case _:
            raise DilleNotImplementedError("Cannot build name with type", node)


def resolve_named_object(node: NameType) -> Tuple[str]:
    name = _get_named_object(node)
    name = tuple(name)
    return name


def format_as_subscript(name: str) -> str:
    val = SUBSCRIPT_NAME_FORMAT.format(name)
    return val
