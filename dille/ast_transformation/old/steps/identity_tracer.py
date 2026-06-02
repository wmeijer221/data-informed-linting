import ast


from dille.ast_transformation.old.steps.trace_decorator import non_recursive_trace_new_nodes


class IdentityTracer(ast.NodeTransformer):
    @non_recursive_trace_new_nodes
    def generic_visit(self, node):
        res = super().generic_visit(node)
        return res
