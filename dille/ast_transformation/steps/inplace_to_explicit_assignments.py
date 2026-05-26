import astroid
import astroid.nodes as nodes
from collections.abc import Sequence
from typing import Optional, Union

from dille.ast_transformation.util.safe_deepcopy import safe_deepcopy
from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin

DEFAULT_INPLACE_KEYS = ("inplace",)


class InplaceToExplicitAssignment(AstroidTransformer):
    """
    Transforms method calls with `inplace=True` (or similar configured keys)
    into explicit assignments.

    Example:
        df.drop(X, inplace=True) -> df = df.drop(X)
        data['df'].drop(X, inplace=True) -> data['df'] = data['df'].drop(X)
    """

    def __init__(self, inplace_keys: Optional[Sequence[str]] = None):
        self._inplace_keys = inplace_keys if inplace_keys is not None else DEFAULT_INPLACE_KEYS

    def get_registrations(self):
        return [
            (nodes.Expr, self.rewrite_inplace_to_assignment),
        ]

    @link_new_nodes_to_origin
    def rewrite_inplace_to_assignment(self, node: nodes.Expr) -> Union[nodes.Assign, nodes.Expr]:
        if not isinstance(node.value, nodes.Call):
            return node
        call = node.value

        # Check if any of the configured inplace keys are present and set to True
        inplace_keyword: Optional[nodes.Keyword] = None
        for kw in call.keywords:
            if kw.arg in self._inplace_keys:
                # We check if the value is truthy (usually True)
                if isinstance(kw.value, nodes.Const) and kw.value.value is True:
                    inplace_keyword = kw
                    break

        if not inplace_keyword:
            return node

        # Ensure we are calling a method on an object (Attribute)
        if not isinstance(call.func, nodes.Attribute):
            # If it's just a function call like drop(df, inplace=True),
            # we don't know what to assign it back to without more context.
            return node

        caller_node = call.func.expr

        # Create the assignment target based on the caller node
        target = self._create_assignment_target(caller_node)

        # Create a new call node without the inplace keyword
        new_call: nodes.Call = safe_deepcopy(call) # type: ignore
        new_call.keywords = [kw for kw in new_call.keywords if kw.arg != inplace_keyword.arg]

        # Create the assignment
        assignment = nodes.Assign(
            parent=node.parent,
            lineno=call.lineno,
            col_offset=call.col_offset,
            end_lineno=call.end_lineno,
            end_col_offset=call.end_col_offset,
        )
        # Note: In astroid, we often use postinit for complex nodes
        assignment.postinit(targets=[target], value=new_call, type_annotation=None)

        # Update parent pointers if possible (though trace_new_nodes might handle this)
        target.parent = assignment
        new_call.parent = assignment

        return assignment

    def _create_assignment_target(self, node: nodes.NodeNG) -> nodes.NodeNG:
        """
        Converts a node used in a 'Load' context into a suitable 'Store' context node
        for an assignment target.
        """
        if isinstance(node, nodes.Name):
            return nodes.AssignName(
                name=node.name,
                parent=None,
                lineno=node.lineno,
                col_offset=node.col_offset,
                end_lineno=node.end_lineno,
                end_col_offset=node.end_col_offset,
            )
        if isinstance(node, nodes.Attribute):
            new_node = nodes.AssignAttr(
                attrname=node.attrname,
                parent=None,
                lineno=node.lineno,
                col_offset=node.col_offset,
                end_lineno=node.end_lineno,
                end_col_offset=node.end_col_offset,
            )
            new_node.postinit(expr=safe_deepcopy(node.expr))
            return new_node
        if isinstance(node, nodes.Subscript):
            new_node = nodes.Subscript(
                ctx=astroid.Context.Store,
                parent=None,
                lineno=node.lineno,
                col_offset=node.col_offset,
                end_lineno=node.end_lineno,
                end_col_offset=node.end_col_offset,
            )
            new_node.postinit(value=safe_deepcopy(node.value), slice=safe_deepcopy(node.slice))
            return new_node

        raise ValueError(f"Received unsupported node {node}")
