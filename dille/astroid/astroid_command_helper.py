from typing import Any, Optional, Tuple

import astroid.nodes as nodes

from dille.exceptions.dille_exception import DilleException
from dille.util.command_helper import CommandHelper, CommandResolverException


class AstroidCommandHelper[TReturn](CommandHelper[nodes.NodeNG, TReturn]):
    """
    Allows you to implement a astroid method handler like the `visit_*`
    methods provided by Pylint, such that, depending on the astroid node
    that is passed as an argument, the called method changes.
    """

    def __init__(self, *, invoker: Optional[Any] = None, command_prefix: str = 'visit_'):
        super().__init__(
            invoker=invoker,
            command_prefix=command_prefix,
            command_resolver=self._astroid_object_to_command,
            pass_command_to_invoker=True
        )

    def __call__(self, node: nodes.NodeNG, **kwargs: Any) -> Any:
        res = self.invoke_command(node, **kwargs)
        return res

    def safe_invoke_command(self, node: nodes.NodeNG, **kwargs) -> Tuple[bool, TReturn | None]:
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        res = super().safe_invoke_command(node, **kwargs)
        return res

    def invoke_command(self, node: nodes.NodeNG, **kwargs) -> TReturn:
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        res = super().invoke_command(node, **kwargs)
        return res

    def get_command(self, node: nodes.NodeNG):
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        res = super().get_command(node)
        return res

    def _astroid_object_to_command(self, node: nodes.NodeNG):
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        clz = node.__class__.__name__.lower()
        method_key = f"{self._command_prefix}{clz}"
        return method_key


class AstroidVisitor[TReturn](AstroidCommandHelper[TReturn]):
    def __init__(self):
        super().__init__(invoker=self, command_prefix='visit_')

    def generic_visit(self, node: nodes.NodeNG) -> None:
        for child in node.get_children():
            self.visit(child)

    def visit(self, node: nodes.NodeNG) -> None:
        try:
            method = self.get_command(node)
            method(self._invoker, node)
        except CommandResolverException:
            # This is raised when the command does not exist,
            # which is fine if we don't want a specific visitor
            # method for this particular node type.
            pass

        self.generic_visit(node)
