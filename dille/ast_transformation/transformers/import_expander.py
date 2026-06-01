from typing import Dict, Union, TypeAlias, Set, List
from itertools import pairwise

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.base_transformers.child_injection_transformer import ChildInjectionTransformer
from dille.ast_transformation.types import TransformerRegistration
from dille.ast_transformation.node_factories import build_import, build_name, build_attribute


_Import: TypeAlias = Union[nodes.Import, nodes.ImportFrom]


class ImportExpander(ChildInjectionTransformer, AstroidTransformer):
    """
    Expands imports such that aliases are removed, and all
    references to imported entities are extended.

    For example `from sklearn.preprocessing import StandardScaler as Scaler; ss = Scaler()`
    is transformed to `import sklearn.preprocessing; ss = sklearn.preprocessing.StandardScaler()`
    """

    def __init__(self) -> None:
        super().__init__()
        self.__alias_to_fullname_mapping: Dict[str, list[str]] = dict()
        self.__processed_names = set()

    def get_initial_registrations(self) -> List[TransformerRegistration]:
        registrations = [(_Import, self.__register_import), (nodes.Name, self.__update_import_reference)]
        return registrations

    def __register_import(self, node: _Import) -> nodes.Import:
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
        new_aliases = {key: list(reversed((value.split(".")))) for key, value in new_aliases.items()}
        self.__alias_to_fullname_mapping.update(new_aliases)
        return updated_import

    def __update_import_reference(self, node: nodes.Name) -> nodes.Name:
        # Necessary to prevent infinite loops when dealing with,
        # e.g., `from tqdm import tqdm`
        if id(node) in self.__processed_names:
            return node

        # We don't care if we don't know the name.
        if node.name not in self.__alias_to_fullname_mapping:
            return node

        # Builds new attributes + name
        fullname = self.__alias_to_fullname_mapping[node.name]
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
        self.__processed_names.add(id(new_name))
        self.__register_affected_node(node.parent, node, root_part)

        return node

    def __register_affected_node(self, affected_node: nodes.NodeNG, old_name: nodes.Name, new_name: nodes.Name):
        self._register_child_replacement(affected_node, old_name, new_name)
        transform_method = self._get_update_child_of_affected_nodes_method()
        new_transformer = (type(affected_node), transform_method)
        self._register_additional_transformer(new_transformer)
