import astroid

from dille.util.command_helper.command_helper import CommandHelper


class AstroidCommandHelper(CommandHelper):
    """
    Allows you to implement a astroid method handler like the `visit_*`
    methods provided by Pylint, such that, depending on the astroid node
    that is passed as an argument, the called method changes.
    """

    def __init__(self, subject, command_prefix):
        super().__init__(
            subject,
            command_prefix,
            self._astroid_object_to_key,
            pass_key_to_command=True
        )

    def safe_call(self, node: astroid.NodeNG, **kwargs):
        assert isinstance(node, astroid.NodeNG), \
            f"Object {node} is not an astroid object"
        return super().safe_call(node, **kwargs)

    def call(self, node: astroid.NodeNG, **kwargs):
        assert isinstance(node, astroid.NodeNG), \
            f"Object {node} is not an astroid object"
        return super().call(node, **kwargs)

    def get_command(self, node: astroid.NodeNG):
        assert isinstance(node, astroid.NodeNG), \
            f"Object {node} is not an astroid object"
        return super().get_command(node)

    def _astroid_object_to_key(self, node: astroid.NodeNG):
        assert isinstance(node, astroid.NodeNG), \
            f"Object {node} is not an astroid object"
        clz = node.__class__.__name__.lower()
        method_key = f'{self._command_prefix}{clz}'
        return method_key
