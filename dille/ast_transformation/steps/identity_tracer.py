import astroid.nodes as nodes

from dille.ast_transformation.util.trace_decorator import non_recursive_trace_new_nodes
from dille.ast_transformation.astroid_transformer import AstroidTransformer


class IdentityTracer(AstroidTransformer):
    def get_registrations(self):
        listeners = [(cls, self._trace_identity) for cls in nodes.ALL_NODE_CLASSES if isinstance(cls, nodes.NodeNG)]
        return listeners

    @non_recursive_trace_new_nodes
    def _trace_identity(self, node):
        return node
