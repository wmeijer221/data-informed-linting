import ast

# TODO: Now that this exists, we can purge nodes.Expr from the rest of the codebase,
# as it's literally impossible to have them now.
# NOTE: This transformation does not exist in `astroid.ast_transformation.transformers` yet.


class ExpressionToAssignment(ast.NodeTransformer):
    """
    Removes all expressions from the code,
    and turns them into assignments.
    """

    def __init__(self) -> None:
        self._counter = 0

    def visit_Expr(self, node: ast.Expr) -> ast.Assign | ast.stmt:
        name_node = ast.Name(self._next_name(), ctx=ast.Load())
        assign_node = ast.Assign(targets=[name_node], value=node.value)
        return assign_node

    def _next_name(self):
        name = f"_dil_eta_{self._counter}"
        self._counter += 1
        return name
