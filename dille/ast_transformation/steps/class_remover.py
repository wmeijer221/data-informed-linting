import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.node_factory import build_empty_node


class ClassRemover(AstroidTransformer):
    """
    Removes all class definitions from the AST.
    """

    def get_initial_registrations(self):
        return [
            (nodes.ClassDef, self.visit_class_def),
        ]

    def visit_class_def(self, node: nodes.ClassDef):
        assert node.parent is not None
        stub = build_empty_node(node.parent)
        return stub
