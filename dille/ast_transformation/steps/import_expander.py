from typing import Dict, Union, TypeAlias, Set, Type, Tuple, List
from itertools import pairwise

import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.node_factory import build_import, build_name, build_attribute


Import: TypeAlias = Union[nodes.Import, nodes.ImportFrom]


class ImportExpander(AstroidTransformer):
    """
    Expands imports such that aliases are removed, and all
    references to imported entities are extended.

    For example `from sklearn.preprocessing import StandardScaler as Scaler; ss = Scaler()`
    is transformed to `import sklearn.preprocessing; ss = sklearn.preprocessing.StandardScaler()`
    """

    def __init__(self) -> None:
        self._alias_to_fullname_mapping: Dict[str, list[str]] = dict()
        self._processed_names = set()
        self._affected_node_to_new_child_mapping: dict[int, List[Tuple[nodes.Name, nodes.Name]]] = dict()
        self._additional_registration_types: Set[Type[nodes.NodeNG]] = set()

    def get_registrations(self):
        return [
            (Import, self._register_import),
            (nodes.Name, self._update_import_reference)
        ]

    def _register_import(self, node: Import) -> nodes.Import:
        if isinstance(node, nodes.Import):
            new_aliases = {alias[1]: alias[0] for alias in node.names if alias[1] is not None}
            new_names = set(alias[0] for alias in node.names)
            new_names = [(alias, None) for alias in new_names]
            node.names = new_names  # type: ignore
            updated_import = node
        else:
            new_aliases = dict()
            modnames: Set[str] = set()
            for name, asname in node.names:
                fullname = f"{node.modname}.{name}"
                key = asname if asname is not None else name
                new_aliases[key] = fullname
                assert node.modname is not None
                modnames.add(node.modname)
            new_names = list((alias, None) for alias in modnames)
            assert node.parent is not None
            updated_import = build_import(node.parent, new_names)  # type: ignore

        # We split it up, as we used the individual components
        # when replacing the names.
        new_aliases = {
            key: list(reversed((value.split("."))))
            for key, value in new_aliases.items()
        }
        self._alias_to_fullname_mapping.update(new_aliases)
        return updated_import

    def _update_import_reference(self, node: nodes.Name) -> nodes.Name:
        # Necessary to prevent infinite loops when dealing with,
        # e.g., `from tqdm import tqdm`
        if id(node) in self._processed_names:
            return node

        # We don't care if we don't know the name.
        if not node.name in self._alias_to_fullname_mapping:
            return node

        fullname = self._alias_to_fullname_mapping[node.name]

        # Builds new attributes + name
        assert node.parent is not None
        current = node.parent
        new_parts = list()
        for part in fullname[:-1]:
            current = build_attribute(parent=nodes.SYNTHETIC_ROOT, attrname=part)
            new_parts.append(current)
        new_name = build_name(parent=nodes.SYNTHETIC_ROOT, value=fullname[-1])
        new_parts.append(new_name)

        # Fixes expressions
        for attr, expr in pairwise(new_parts):
            assert isinstance(attr, nodes.Attribute)
            attr.postinit(expr=expr)
            expr.parent = attr

        root_part = new_parts[0]

        self._processed_names.add(id(new_name))
        self._register_affected_node(node.parent, node, root_part)

        return node

    def _register_affected_node(self, affected_node: nodes.NodeNG, old_name: nodes.Name, new_name: nodes.Name):
        affected_node_id = id(affected_node)
        if affected_node_id not in self._affected_node_to_new_child_mapping:
            self._affected_node_to_new_child_mapping[affected_node_id] = list()
        new_entry = (old_name, new_name)
        self._affected_node_to_new_child_mapping[affected_node_id].append(new_entry)

        # Registers new callback iff a callback for that type doesn't already exist.
        ParentNodeType = type(affected_node)
        if ParentNodeType not in self._additional_registration_types:
            self._additional_registration_types.add(ParentNodeType)
            self._register_additional_transformer((ParentNodeType, self._update_child_of_affected_nodes))

    def _update_child_of_affected_nodes(self, node: nodes.NodeNG) -> nodes.NodeNG:
        if id(node) not in self._affected_node_to_new_child_mapping:
            return node

        success = False
        replacements = self._affected_node_to_new_child_mapping[id(node)]
        fields = [*node._astroid_fields, *node._other_fields, *node._other_other_fields]

        for old_node, new_node in replacements:
            for attrname in fields:
                value = getattr(node, attrname)
                if value is old_node:
                    # Overwrites it when a regular attribute
                    setattr(node, attrname, new_node)
                    success = True
                    break
                elif isinstance(value, list):
                    # Injects it when it isn't.
                    for index, item in enumerate(value):
                        if item is old_node:
                            value[index] = new_node
                            success = True
                            break
                    if success:
                        break

            assert success

        # Clean up
        del self._affected_node_to_new_child_mapping[id(node)]
        # TODO: when the dict is empty, there's no need to continue listening
        # for a particular node, so we could potentially remove it?

        return node
