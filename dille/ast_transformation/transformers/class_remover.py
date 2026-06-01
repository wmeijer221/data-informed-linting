from typing import Sequence

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.types import TransformerRegistration
from dille.ast_transformation.node_factories import build_empty_node


class ClassRemover(AstroidTransformer):
    """
    Removes all class definitions from the AST.
    """

    def get_initial_registrations(self) -> Sequence[TransformerRegistration]:
        registrations = [
            (nodes.ClassDef, self.__remove_class_def),
        ]
        return registrations

    def __remove_class_def(self, node: nodes.ClassDef) -> nodes.EmptyNode:
        assert node.parent is not None
        stub = build_empty_node(node.parent)
        return stub
