from typing import Any, Optional

import astroid.nodes as nodes

from dille.util.command_helper import CommandHelper


class AstroidCommandHelper[TReturn](CommandHelper[nodes.NodeNG, TReturn]):
    """
    Allows you to implement a astroid method handler like the `visit_*`
    methods provided by Pylint, such that, depending on the astroid node
    that is passed as an argument, the called method changes.
    """

    def __init__(self, *, invoker: Optional[Any] = None, command_prefix: str = "visit_", pass_command_to_invoker=True):
        super().__init__(
            invoker=invoker,
            command_prefix=command_prefix,
            command_suffix_resolver=self._astroid_node_to_suffix,
            pass_command_to_invoker=pass_command_to_invoker,
        )

    def __call__(self, node: nodes.NodeNG, **kwargs: Any) -> Any:
        res = self.invoke_command(node, **kwargs)
        return res

    def _astroid_node_to_suffix(self, node: nodes.NodeNG):
        assert isinstance(node, nodes.NodeNG), type(node)
        clz = node.__class__.__name__.lower()
        return clz


class AstroidVisitor[TReturn](AstroidCommandHelper[TReturn]):
    def __init__(self):
        super().__init__(invoker=self, command_prefix="visit_")

    def generic_visit(self, node: nodes.NodeNG) -> None:
        for child in node.get_children():
            self.visit(child)

    def visit(self, node: nodes.NodeNG) -> None:
        self.safe_invoke_command(node)
        self.generic_visit(node)
