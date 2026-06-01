from collections.abc import Sequence
from typing import Optional, Union

from astroid import Context
import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.types import TransformerRegistration
from dille.ast_transformation.node_factories import build_assign, build_assign_name, build_assign_attr, build_subscript

_DEFAULT_INPLACE_KEYS = ("inplace",)


class InplaceToExplicitAssignment(AstroidTransformer):
    """
    Transforms method calls with `inplace=True` (or similar configured keys)
    into explicit assignments.

    Example:
        df.drop(X, inplace=True) -> df = df.drop(X)
        data['df'].drop(X, inplace=True) -> data['df'] = data['df'].drop(X)
    """

    def __init__(self, inplace_keys: Optional[Sequence[str]] = None):
        self.__inplace_keys = inplace_keys if inplace_keys is not None else _DEFAULT_INPLACE_KEYS

    def get_initial_registrations(self) -> Sequence[TransformerRegistration]:
        registrations = [
            (nodes.Expr, self.__rewrite_inplace_to_explicit_assignment),
        ]
        return registrations

    def __rewrite_inplace_to_explicit_assignment(self, node: nodes.Expr) -> Union[nodes.Expr, nodes.Assign]:
        if not isinstance(node.value, nodes.Call):
            return node
        call = node.value

        # Check if any of the configured inplace keys are present and set to True
        inplace_keyword: Optional[nodes.Keyword] = None
        for kw in call.keywords:
            if kw.arg in self.__inplace_keys:
                # We check if the value is truthy.
                if isinstance(kw.value, nodes.Const) and kw.value.value is True:
                    inplace_keyword = kw
                    break

        if not inplace_keyword:
            return node

        # We assume the assigned value is the object itself, meaning the call
        # must be to an attribute of it.
        if not isinstance(call.func, nodes.Attribute):
            return node
        # We need the the expression to which the call is made to be some assignable object.
        if not isinstance(call.func.expr, Union[nodes.Name, nodes.Attribute, nodes.Subscript]):
            return node

        # Create the assignment
        assert node.parent is not None
        assignment = build_assign(parent=node.parent)

        # Create a new call node without the inplace keyword
        call.keywords = [kw for kw in call.keywords if kw != inplace_keyword]
        call.parent = assignment

        # Create the assignment target based on the caller node
        if isinstance(call.func.expr, nodes.Name):
            target = build_assign_name(parent=assignment, value=call.func.expr.name)
        elif isinstance(call.func.expr, nodes.Attribute):
            target = build_assign_attr(parent=assignment, attrname=call.func.expr.attrname)
            target.postinit(expr=call.func.expr.expr)
            call.func.expr.expr.parent = target
        elif isinstance(call.func.expr, nodes.Subscript):
            target = build_subscript(parent=assignment, ctx=Context.Store)
            target.postinit(value=call.func.expr.value, slice=call.func.expr.slice)
            call.func.expr.value.parent = target
            call.func.expr.slice.parent = target

        # Note: In astroid, we often use postinit for complex nodes
        assignment.postinit(targets=[target], value=call, type_annotation=None)

        return assignment
