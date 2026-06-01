from typing import List

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.priority import PriorityLevel, transformation_priority
from dille.ast_transformation.node_identity import has_identity, set_identity
from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.types import TransformerRegistration
from dille.ast_transformation.node_identity import NodeIdentity


class IdentityTracer(AstroidTransformer):
    def get_initial_registrations(self) -> List[TransformerRegistration]:
        # NOTE: We could, in principle, try to trace everything; however,
        # this adds a HUGE runtime overhead, so we better only do a subset.
        # registrations = [
        #     (cls, self._trace_origin)
        #     for cls in nodes.ALL_NODE_CLASSES
        #     if isinstance(cls, Type) and issubclass(cls, nodes.NodeNG)
        # ]
        registrations = [(nodes.Call, self.__trace_identity), (nodes.Call, self.__assert_has_identity)]
        return registrations

    @transformation_priority(PriorityLevel.LEVEL_10)
    def __trace_identity(self, node:  nodes.NodeNG) -> nodes.NodeNG:
        if has_identity(node):
            return node

        identity = NodeIdentity(
            transform_name=self.__trace_identity.__name__,
            node_type_name=str(node.__class__),
            lineno=node.lineno,
            end_lineno=node.end_lineno,
            col_offset=node.col_offset,
            end_col_offset=node.end_col_offset,
        )
        set_identity(node, identity)

        return node

    @transformation_priority(PriorityLevel.LEVEL_0)
    def __assert_has_identity(self, node: nodes.Call) -> nodes.Call:
        assert has_identity(node)
        return node
