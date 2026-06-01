import ast
from copy import deepcopy
from typing import Optional

from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes


class CallArgumentExtractor(ast.NodeTransformer):
    """
    Replaces all arguments in a call with assigned names,
    and creates their respective assignments. This transformation
    is applied recursively; i.e., it can deal with nested calls like
    `a = f(g(h(x='asdf')))` where each of these statements it put on a
    separate line.
    """

    def __init__(self, counter: Optional[int] = None):
        self.counter = 0 if counter is None else counter

    def _next_name(self):
        name = f"_dil_cae_{self.counter}"
        self.counter += 1
        return name

    @trace_new_nodes
    def visit_Assign(self, node: ast.Assign):
        if not isinstance(node.value, ast.Call):
            return node
        extract = self._extract_from_call(node.value)
        call = extract[-1]
        extract = extract[:-1]
        targets = deepcopy(node.targets)
        assign = ast.Assign(targets=targets, value=call, type_comment=node.type_comment)
        extract = self._expand(extract)
        extract = [*extract, assign]
        return extract

    @trace_new_nodes
    def visit_AnnAssign(self, node: ast.AnnAssign):
        if not isinstance(node.value, ast.Call):
            return node
        extract = self._extract_from_call(node.value)
        call = extract[-1]
        extract = extract[:-1]
        target = deepcopy(node.target)
        assign = ast.AnnAssign(
            target=target,
            value=call,
            annotation=node.annotation,
            simple=node.simple,
        )
        extract = self._expand(extract)
        extract = [*extract, assign]
        return extract

    @trace_new_nodes
    def visit_AugAssign(self, node: ast.AugAssign):
        if not isinstance(node.value, ast.Call):
            return node
        extract = self._extract_from_call(node.value)
        call = extract[-1]
        extract = extract[:-1]
        target = deepcopy(node.target)
        assign = ast.AugAssign(target=target, value=call, op=node.op)
        extract = self._expand(extract)
        extract = [*extract, assign]
        return extract

    @trace_new_nodes
    def visit_Expr(self, node: ast.Expr):
        if not isinstance(node.value, ast.Call):
            return node
        extract = self._extract_from_call(node.value)
        call = extract[-1]
        extract = extract[:-1]
        expr = ast.Expr(value=call)
        extract = self._expand(extract)
        extract = [*extract, expr]
        return extract

    def _expand(self, nodes: list[ast.AST]) -> list[ast.AST]:
        # We process all assignments as well to resolve nested calls.
        all_expanded = list()
        for ext in nodes:
            expanded = self.visit(ext)
            if isinstance(expanded, ast.AST):
                all_expanded.append(expanded)
            else:
                all_expanded.extend(expanded)
        return all_expanded

    def _extract_from_call(self, node: ast.Call):
        # Creates assignments.
        assigns = {
            i: ast.Assign(
                targets=[ast.Name(id=self._next_name(), ctx=ast.Store())],
                value=arg if arg is not None else ast.Constant(value=None),
            )
            for i, arg in enumerate(node.args)
            if not isinstance(arg, ast.Name)
        }
        kw_assigns = {
            kwarg.arg: ast.Assign(
                targets=[ast.Name(id=self._next_name(), ctx=ast.Store())],
                value=(
                    kwarg.value if kwarg.value is not None else ast.Constant(value=None)
                ),
            )
            for kwarg in node.keywords
            if not isinstance(kwarg.value, ast.Name)
        }
        # Creates a new call.
        new_call = ast.Call(
            func=node.func,
            args=[
                (
                    ast.Name(id=assigns[i].targets[0].id, ctx=ast.Load())
                    if i in assigns
                    else arg
                )
                for i, arg in enumerate(node.args)
            ],
            keywords=[
                ast.keyword(
                    arg=kwarg.arg,
                    value=(
                        ast.Name(id=kw_assigns[kwarg.arg].targets[0].id, ctx=ast.Load())
                        if kwarg.arg in kw_assigns
                        else kwarg.value
                    ),
                )
                for kwarg in node.keywords
            ],
        )
        assigns = list(assigns.values())
        kw_assigns = list(kw_assigns.values())
        stmts = [*assigns, *kw_assigns, new_call]
        return stmts
