import astroid.nodes as nodes
from copy import deepcopy
from typing import Any, Tuple, Union

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_decorator import trace_new_nodes


class CallArgumentExtractor(AstroidTransformer):
    """
    Replaces all arguments in a call with assigned names,
    and creates their respective assignments. This transformation
    is applied recursively; i.e., it can deal with nested calls like
    `a = f(g(h(x='asdf')))` where each of these statements it put on a
    separate line.

    This transformer correctly handles calls within function definitions and 
    other nested scopes by identifying statements in any block-level context.
    """

    def __init__(self):
        self._counter = 0

    def get_registrations(self):
        """Registers callbacks for AST nodes that may contain function calls."""
        return [
            (nodes.Assign, self.visit_statement),
            (nodes.AnnAssign, self.visit_statement),
            (nodes.AugAssign, self.visit_statement),
            (nodes.Expr, self.visit_statement),
        ]

    def _next_name(self) -> str:
        """Generates a unique variable name to avoid collisions."""
        name = f"_dil_cae_{self._counter}"
        self._counter += 1
        return name

    @trace_new_nodes
    def visit_statement(self, node: Union[nodes.Assign, nodes.AnnAssign, nodes.AugAssign, nodes.Expr]):
        """Extracts arguments from function calls and replaces the node in the parent's body."""
        if not (hasattr(node, "value") and isinstance(node.value, nodes.Call)):
            return node

        call = node.value
        # Extract arguments and keywords that are not already names
        assigns, new_args, new_keywords = self._extract_args(call)

        if not assigns:
            return node

        # Recursively process the new assignments to handle nested calls
        all_stmts = list()
        for assign in assigns:
            res = self.visit_statement(node=assign)
            if isinstance(res, list):
                all_stmts.extend(res)
            elif res is not None:
                all_stmts.append(res)

        # Create a new version of the original statement with the simplified call
        new_node = deepcopy(node)
        new_call = deepcopy(call)
        
        # Update call arguments and keywords
        new_call.postinit(
            func=deepcopy(call.func),
            args=new_args,
            keywords=new_keywords
        )
        new_node.value = new_call

        # For AnnAssign and AugAssign, we need to preserve their specific fields
        # deepcopy(node) already does this, but we update the value.
        all_stmts.append(new_node)

        # Replace the original node in the parent's body
        if hasattr(node.parent, "body") and isinstance(node.parent.body, list):
            body = node.parent.body
            try:
                idx = body.index(node)
                body[idx : idx + 1] = all_stmts
                for stmt in all_stmts:
                    stmt.parent = node.parent
                return all_stmts[0]
            except ValueError:
                pass
        
        # If no parent or not in a body, just return the list of statements (needed for recursion)
        return all_stmts

    def _extract_args(self, call: nodes.Call) -> Tuple[list[nodes.Assign], list[nodes.NodeNG], list[nodes.Keyword]]:
        """Identifies non-Name arguments and creates assignments for them."""
        assigns = list()
        new_args = list()
        new_keywords = list()

        for arg in call.args:
            if isinstance(arg, nodes.Name):
                new_args.append(deepcopy(arg))
            else:
                new_name = self._next_name()
                assigns.append(self._make_assign(new_name, deepcopy(arg)))
                new_args.append(nodes.Name(name=new_name, lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None))

        for kw in call.keywords:
            if isinstance(kw.value, nodes.Name):
                new_keywords.append(deepcopy(kw))
            else:
                new_name = self._next_name()
                assigns.append(self._make_assign(new_name, deepcopy(kw.value)))
                new_kw = nodes.Keyword(arg=kw.arg, lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None)
                new_kw.postinit(value=nodes.Name(name=new_name, lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None))
                new_keywords.append(new_kw)

        return assigns, new_args, new_keywords

    def _make_assign(self, name: str, value: nodes.NodeNG) -> nodes.Assign:
        """Helper to create a standard assignment node."""
        assign = nodes.Assign(lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None)
        target = nodes.AssignName(name=name, parent=assign, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
        assign.postinit(targets=[target], value=value, type_annotation=None)
        return assign