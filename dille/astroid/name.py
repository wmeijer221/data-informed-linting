from collections.abc import Generator
from typing import Tuple

import astroid

from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError


SUBSCRIPT_NAME_FORMAT = "[{}]"

NameType = astroid.Subscript | astroid.Name | astroid.AssignName | astroid.AssignAttr | astroid.Attribute


def _get_named_object(node: NameType) -> Generator[str, None, None]:
    """Helper method to get the full named object."""
    match (type(node)):
        case astroid.Subscript:
            if not isinstance(node.slice, astroid.Const):
                raise DilleNotImplementedError(
                    "Cannot build name with slice", node.slice)
            keys = resolve_named_object(node.value)
            yield from keys
            yield SUBSCRIPT_NAME_FORMAT.format(node.slice.value)
        case astroid.Attribute | astroid.AssignAttr:
            keys = resolve_named_object(node.expr)
            yield from keys
            yield node.attrname
        case astroid.Name | astroid.AssignName:
            yield node.name
        case _:
            raise DilleNotImplementedError("Cannot build name with type", node)


def resolve_named_object(node: NameType) -> Tuple[str]:
    name = _get_named_object(node)
    name = tuple(name)
    return name
