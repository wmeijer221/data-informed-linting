import ast


class ClassRemover(ast.NodeTransformer):
    def visit_ClassDef(self, node):
        return None
