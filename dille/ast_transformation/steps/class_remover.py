import astroid.nodes as nodes
from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_decorator import trace_new_nodes


class ClassRemover(AstroidTransformer):
    """
    Removes all class definitions from the AST.
    """

    def get_registrations(self):
        return [
            (nodes.ClassDef, self.visit_class_def),
        ]

    @trace_new_nodes
    def visit_class_def(self, node: nodes.ClassDef):
        # To remove a node in astroid during visit_transforms, 
        # we need to remove it from its parent's body.
        if hasattr(node.parent, "body") and isinstance(node.parent.body, list):
            try:
                idx = node.parent.body.index(node)
                node.parent.body.pop(idx)
            except ValueError:
                pass
        return None
