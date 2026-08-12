import ast
from copy import deepcopy

from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes

INPLACE_KEY = "inplace"


class InplaceToExplicitAssignment(ast.NodeTransformer):

    @trace_new_nodes
    def visit_Call(self, call: ast.Call) -> ast.Assign | ast.Call:
        # Various APIs use syntactic sugar like `df.drop(X, inplace=True)`
        # which is equivalent to `df = df.drop(X)`. This step transforms
        # the former to the latter for uniform processing.
        # in principle, you should also check for and kw.value.value == True
        if not any(kw.arg == INPLACE_KEY for kw in call.keywords):
            return call
        func = call.func
        if not isinstance(func, ast.Attribute):
            raise ValueError("func should be an Attribute")
        target_name = func.value
        if not isinstance(target_name, ast.Name):
            raise ValueError("call.func.value should be Name")
        new_target = deepcopy(target_name)
        new_function = deepcopy(call)
        new_function.keywords = [kw for kw in new_function.keywords if kw.arg != INPLACE_KEY]
        new_call = ast.Assign(targets=[new_target], value=new_function)
        return new_call

    @trace_new_nodes
    def visit_Expr(self, node: ast.Expr) -> ast.stmt:
        if isinstance(node.value, ast.Call):
            new_value = self.visit_Call(node.value)
            if isinstance(new_value, ast.stmt):
                return new_value
            else:
                node.value = new_value
        return node
