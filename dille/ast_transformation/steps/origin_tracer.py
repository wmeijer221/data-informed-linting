import astroid.nodes as nodes

from dille.ast_transformation.util.trace_origin_decorator import has_origin, set_origin
from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import OriginDetails


class OriginTracer(AstroidTransformer):
    def get_initial_registrations(self):
        # NOTE: We could, in principle, try to trace everything; however,
        # this adds a HUGE runtime overhead, so we better only do a subset.
        # listeners = [
        #     (cls, self._trace_origin)
        #     for cls in nodes.ALL_NODE_CLASSES
        #     if isinstance(cls, Type) and issubclass(cls, nodes.NodeNG)
        # ]
        listeners = [(nodes.Call, self._trace_origin), (nodes.Call, self._assert_has_origin)]
        return listeners

    def _trace_origin(self, node):
        if has_origin(node):
            return node

        details = OriginDetails(
            self._trace_origin.__name__,
            node_type_name=str(node.__class__),
            lineno=node.lineno,
            end_lineno=node.end_lineno,
            col_offset=node.col_offset,
            end_col_offset=node.end_col_offset,
        )
        set_origin(node, details)

        return node

    def _assert_has_origin(self, node: nodes.Call) -> nodes.Call:
        assert has_origin(node)
        return node
