from collections.abc import Callable
from typing import Tuple, Type, TypeAlias, TypeVar

import astroid.nodes as nodes

_TNodeNG = TypeVar("_TNodeNG", bound=nodes.NodeNG)

NodeNGType: TypeAlias = Type[_TNodeNG]
TransformerMethod: TypeAlias = Callable[[_TNodeNG], nodes.NodeNG]
TransformerRegistration = Tuple[NodeNGType, TransformerMethod]

AssignmentLike: TypeAlias = nodes.Assign | nodes.AnnAssign | nodes.AugAssign | nodes.Expr
NodeWithBody: TypeAlias = (
    nodes.Module
    | nodes.FunctionDef
    | nodes.ClassDef
    | nodes.If
    | nodes.For
    | nodes.While
    | nodes.Try
    | nodes.TryStar
    | nodes.With
)
