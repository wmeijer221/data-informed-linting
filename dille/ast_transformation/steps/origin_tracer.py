import astroid.nodes as nodes

from dille.ast_transformation.util.trace_origin_decorator import non_recursive_link_new_nodes_to_origin
from dille.ast_transformation.astroid_transformer import AstroidTransformer


class OriginTracer(AstroidTransformer):
    def get_initial_registrations(self):
        # NOTE: We could, in principle, try to trace everything; however,
        # this adds a HUGE runtime overhead, so we better only do a subset.
        # listeners = [
        #     (cls, self._trace_origin)
        #     for cls in nodes.ALL_NODE_CLASSES
        #     if isinstance(cls, Type) and issubclass(cls, nodes.NodeNG)
        # ]
        listeners = [
            (nodes.Call, self._trace_origin)
        ]
        return listeners

    @non_recursive_link_new_nodes_to_origin
    def _trace_origin(self, node):
        return node
