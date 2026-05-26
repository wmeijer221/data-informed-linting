import astroid
import astroid.nodes as nodes
from collections.abc import Sequence
from typing import Optional, Union

from dille.ast_transformation.util.safe_deepcopy import safe_deepcopy
from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin
from dille.ast_transformation.util.node_factory import *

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

        # Create the assignment
        assert node.parent is not None
        assignment = build_assign(parent=node.parent)

        # Create a new call node without the inplace keyword
        new_call: nodes.Call = safe_deepcopy(call)  # type: ignore
        new_call.keywords = [kw for kw in new_call.keywords if kw.arg != inplace_keyword.arg]
        new_call.parent = assignment

        # Create the assignment target based on the caller node
        if isinstance(call.func.expr, nodes.Name):
            target = build_assign_name(parent=assignment, value=call.func.expr.name)
        elif isinstance(call.func.expr, nodes.Attribute):
            target = build_assign_attr(
                parent=assignment, attrname=call.func.expr.attrname
            )
            target.postinit(expr=safe_deepcopy(call.func.expr.expr))
        elif isinstance(call.func.expr, nodes.Subscript):
            target = build_subscript(parent=assignment, ctx=astroid.Context.Store)
            target.postinit(value=safe_deepcopy(call.func.expr.value), slice=safe_deepcopy(call.func.expr.slice))
        else:
            raise ValueError(f"Received unsupported node {call.func.expr}")

        # Note: In astroid, we often use postinit for complex nodes
        assignment.postinit(targets=[target], value=new_call, type_annotation=None)

        return assignment
