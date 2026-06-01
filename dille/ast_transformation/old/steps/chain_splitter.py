import ast
from copy import deepcopy
from typing import List

from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes


class ChainSplitter(ast.NodeTransformer):
    """
    Transformer module that splits chains of subscripts, attribute and function calls.
    For example, statements like `x = q.att1.att2.a()` are transformed to the multi-liner
    `_dilc_0 = q.attr1.attr2; x = _dilc_0.a()` thus splitting the logic across multiple lines.

    Note: it exclusively does this when the chain's parent node is an
    expression or an assignment other cases (e.g., in function calls) are ignored.
    """

    def __init__(self):
        self.counter = 0

    @trace_new_nodes
    def visit_Assign(self, node: ast.Assign):
        if not isinstance(node.value, (ast.Call, ast.Subscript, ast.Attribute)):
            return node
        chain = self._build_chain(node.value)
        if len(chain) == 1:
            return node
        final: ast.Assign = chain[-1]
        chain = chain[:-1]
        assign = ast.Assign(
            targets=deepcopy(node.targets),
            value=final.value,
            type_comment=node.type_comment,
        )
        output = [*chain, assign]
        return output

    @trace_new_nodes
    def visit_AnnAssign(self, node: ast.AnnAssign):
        if not isinstance(node.value, (ast.Call, ast.Subscript, ast.Attribute)):
            return node
        chain = self._build_chain(node.value)
        if len(chain) == 1:
            return node
        final: ast.Assign = chain[-1]
        chain = chain[:-1]
        assign = ast.AnnAssign(
            target=deepcopy(node.target),
            annotation=node.annotation,
            simple=node.simple,
            value=final.value,
        )
        output = [*chain, assign]
        return output

    @trace_new_nodes
    def visit_AugAssign(self, node: ast.AugAssign):
        if not isinstance(node.value, (ast.Call, ast.Subscript, ast.Attribute)):
            return node
        chain = self._build_chain(node.value)
        if len(chain) == 1:
            return node
        final: ast.Assign = chain[-1]
        chain = chain[:-1]
        assign = ast.AugAssign(
            target=deepcopy(node.target), op=node.op, value=final.value
        )
        output = [*chain, assign]
        return output

    @trace_new_nodes
    def visit_Expr(self, node):
        if not isinstance(node.value, (ast.Call, ast.Subscript, ast.Attribute)):
            return node
        chain = self._build_chain(node.value)
        if len(chain) == 1:
            return node
        final = chain[-1]
        chain = chain[:-1]
        final = final.value
        final = ast.Expr(value=final)
        output = [*chain, final]
        return output

    def _next_name(self):
        name = f"_dil_cs_{self.counter}"
        self.counter += 1
        return name

    def _build_chain(self, node):
        chain_name = None
        assigns: List[ast.Assign] = list()
        while node is not None:
            node_copy = deepcopy(node)
            node = previous = node_copy
            # Traverse down the chain
            if isinstance(node_copy, ast.Subscript):
                node = node_copy.value
            elif isinstance(node_copy, ast.Call):
                node = node_copy.func
            while isinstance(node, ast.Attribute):
                previous = node
                node = node.value

            if not isinstance(node, (ast.Call, ast.Subscript)):
                # Defines the final iteration.
                previous = node
                node = None

            # Updates intermediate chains to use the "previous" assignment
            prev_chain_name = chain_name
            chain_name = ast.Name(id=self._next_name(), ctx=ast.Load())
            if isinstance(previous, ast.Call):
                previous.func = chain_name
            elif isinstance(previous, ast.Subscript):
                previous.value = chain_name
            elif isinstance(previous, ast.Attribute):
                previous.value = chain_name

            # Builds assignment.
            target_id = (
                prev_chain_name.id if prev_chain_name is not None else self._next_name()
            )
            target = ast.Name(id=target_id, ctx=ast.Store())
            new_assign = ast.Assign(targets=[target], value=node_copy)
            assigns.append(new_assign)
        assigns.reverse()
        return assigns
