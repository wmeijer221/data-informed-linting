import astroid.nodes as nodes
from typing import Type

from dille.ast_transformation.util.trace_origin_decorator import non_recursive_trace_new_nodes
from dille.ast_transformation.astroid_transformer import AstroidTransformer


class OriginTracer(AstroidTransformer):
    def get_registrations(self):
        listeners = [
            (cls, self._trace_origin)
            for cls in nodes.ALL_NODE_CLASSES
            if isinstance(cls, Type) and issubclass(cls, nodes.NodeNG)
        ]
        return listeners

    @non_recursive_trace_new_nodes
    def _trace_origin(self, node):
        return node
