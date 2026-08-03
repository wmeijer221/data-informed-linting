from typing import Any, Tuple
import astroid.nodes as nodes

from dille.exceptions.dille_exception import DilleException
from dille.util.command_helper import CommandHelper, CommandResolverException


class AstroidCommandHelper(CommandHelper):
    """
    Allows you to implement a astroid method handler like the `visit_*`
    methods provided by Pylint, such that, depending on the astroid node
    that is passed as an argument, the called method changes.
    """

    def __init__(self, subject, command_prefix):
        super().__init__(subject, command_prefix, self._astroid_object_to_key, pass_key_to_command=True)

    def __call__(self, node: nodes.NodeNG, **kwargs: Any) -> Any:
        res = self.call(node, **kwargs)
        return res

    def safe_call(self, node: nodes.NodeNG, **kwargs) -> Tuple[bool, Any]:
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        res = super().safe_call(node, **kwargs)
        return res

    def call(self, node: nodes.NodeNG, **kwargs) -> Any:
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        res = super().call(node, **kwargs)
        return res

    def get_command(self, node: nodes.NodeNG):
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        res = super().get_command(node)
        return res

    def _astroid_object_to_key(self, node: nodes.NodeNG):
        # TODO: Use CamelCase such that it's consistent with `NodeVisitor` and `ASTWalker`
        if not isinstance(node, nodes.NodeNG):
            raise DilleException(f"Object {node} is not an astroid object")
        clz = node.__class__.__name__.lower()
        method_key = f"{self._command_prefix}{clz}"
        return method_key


class AstroidVisitor(AstroidCommandHelper):
    def generic_visit(self, node: nodes.NodeNG):
        for child in node.get_children():
            self.visit(child)

    def visit(self, node: nodes.NodeNG):
        try:
            method = self.get_command(node)
            method(self._subject, node)
        except CommandResolverException:
            # This is raised when the command does not exist,
            # which is fine if we don't want a specific visitor
            # method for this particular node type.
            pass

        self.generic_visit(node)
