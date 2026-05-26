import astroid.nodes as nodes
from typing import Tuple, Union, List

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin, transfer_origin_details
from dille.ast_transformation.util.safe_deepcopy import safe_deepcopy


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

    @link_new_nodes_to_origin
    def visit_statement(self, node: Union[nodes.Assign, nodes.AnnAssign, nodes.AugAssign, nodes.Expr]):
        """Extracts arguments from function calls and replaces the node in the parent's body."""

        assert node.parent is not None
        node_with_body = node.parent

        all_stmts, success = self._extract_statements(node, node_with_body)

        if not success:
            return node

        # Replace the original node in the parent's body
        if not hasattr(node_with_body, "body"):
            raise ValueError("Missing body field in parent node")
        
        body = getattr(node_with_body, "body")
        if not isinstance(body, list):
            raise ValueError("Missing body field in parent node")

        if isinstance(node_with_body, nodes.If) and node not in body:
            body = getattr(node_with_body, "orelse")

        start_idx = body.index(node)
        start_idx += 1
        for idx, stmt in enumerate(all_stmts, start=start_idx):
            body.insert(idx, stmt)
            stmt.parent = node_with_body
            # The trace is set separately as it is directly
            # directly injected into the parent's body.
            transfer_origin_details(node, stmt, self.visit_statement)

        # The stub replaces the original call.
        stub = nodes.EmptyNode(parent=node.parent)
        return stub

    def _extract_statements(
        self, node: Union[nodes.Assign, nodes.AnnAssign, nodes.AugAssign, nodes.Expr], stmt_parent: nodes.NodeNG
    ) -> Tuple[List[nodes.Assign], bool]:
        # TODO: We should probably implement something like the following; feels like an edge-case though.
        # while (isinstance(node_with_body, Union[nodes.Assign, nodes.AnnAssign, nodes.AugAssign, nodes.Expr])):
        #     node_with_body = node_with_body.parent
        # assert node_with_body is not None

        if not (hasattr(node, "value") and isinstance(node.value, nodes.Call)):
            return node, False

        call = node.value
        # Extract arguments and keywords that are not already names
        assigns, new_args, new_keywords = self._extract_args(call)

        if not assigns:
            return node, False

        # Recursively process the new assignments to handle nested calls
        all_stmts = list()
        for assign in assigns:
            assign.parent = stmt_parent
            res, _ = self._extract_statements(node=assign, stmt_parent=stmt_parent)
            if isinstance(res, list):
                all_stmts.extend(res)
            elif res is not None:
                all_stmts.append(res)

        # Create a new version of the original statement with the simplified call
        new_node = safe_deepcopy(node)
        new_call = safe_deepcopy(call)

        # Update call arguments and keywords
        new_call.postinit(func=safe_deepcopy(call.func), args=new_args, keywords=new_keywords)
        new_node.value = new_call

        # For AnnAssign and AugAssign, we need to preserve their specific fields
        # safe_deepcopy(node) already does this, but we update the value.
        all_stmts.append(new_node)

        return all_stmts, True

    def _extract_args(self, call: nodes.Call) -> Tuple[list[nodes.Assign], list[nodes.NodeNG], list[nodes.Keyword]]:
        """Identifies non-Name arguments and creates assignments for them."""
        assigns = list()
        new_args = list()
        new_keywords = list()

        for arg in call.args:
            if isinstance(arg, nodes.Name):
                new_args.append(safe_deepcopy(arg))
            else:
                new_name = self._next_name()
                assigns.append(self._make_assign(new_name, safe_deepcopy(arg)))
                new_args.append(
                    nodes.Name(name=new_name, lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None)
                )

        for kw in call.keywords:
            if isinstance(kw.value, nodes.Name):
                new_keywords.append(safe_deepcopy(kw))
            else:
                new_name = self._next_name()
                assigns.append(self._make_assign(new_name, safe_deepcopy(kw.value)))
                new_kw = nodes.Keyword(
                    arg=kw.arg, lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None
                )
                new_kw.postinit(
                    value=nodes.Name(
                        name=new_name, lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None
                    )
                )
                new_keywords.append(new_kw)

        return assigns, new_args, new_keywords

    def _make_assign(self, name: str, value: nodes.NodeNG) -> nodes.Assign:
        """Helper to create a standard assignment node."""
        assign = nodes.Assign(lineno=None, col_offset=None, parent=None, end_lineno=None, end_col_offset=None)
        target = nodes.AssignName(name=name, parent=assign, lineno=None, col_offset=None, end_lineno=None, end_col_offset=None)
        assign.postinit(targets=[target], value=value, type_annotation=None)
        return assign
