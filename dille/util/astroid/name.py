from collections.abc import Generator
from typing import Tuple

from dille.util.astroid.stringify import stringify

import astroid

SUBSCRIPT_NAME_FORMAT = "[{}]"


def _resolve_named_object(
    node: astroid.Subscript | astroid.Name | astroid.AssignName | astroid.AssignAttr | astroid.Attribute,
) -> Tuple:
    def __get_named_object(
        node: astroid.Subscript | astroid.Name | astroid.AssignName | astroid.AssignAttr | astroid.Attribute,
    ) -> Generator[str, None, None]:
        match (type(node)):
            case astroid.Subscript:
                if not isinstance(node.slice, astroid.Const):
                    raise ValueError(f"Cannot build name with slice {stringify(node.slice)}")
                keys = _resolve_named_object(node.value)
                yield from keys
                yield SUBSCRIPT_NAME_FORMAT.format(node.slice.value)
            case astroid.Attribute | astroid.AssignAttr:
                keys = _resolve_named_object(node.expr)
                yield from keys
                yield node.attrname
            case astroid.Name | astroid.AssignName:
                yield node.name
            case _:
                raise ValueError(f"Cannot build name with {type(node)}")

    name = __get_named_object(node)
    name = tuple(name)
    return name


def get_timestamp_from(node: astroid.NodeNG) -> int:
    timestamp = node.lineno
    return timestamp
