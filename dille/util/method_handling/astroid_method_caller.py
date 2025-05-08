import astroid

from dille.util.method_handling.patterned_method_handler import PatternedMethodCaller


class AstroidMethodCaller(PatternedMethodCaller):
    """
    Allows you to implement a astroid method handler like the `visit_*`
    methods provided by Pylint, such that, depending on the astroid node
    that is passed as an argument, the called method changes.
    """

    def __init__(self, subject, method_pattern):
        super().__init__(subject, method_pattern, self._astroid_object_to_key)

    def _astroid_object_to_key(self, node: astroid.NodeNG):
        assert isinstance(
            node, astroid.NodeNG), f"Object {node} is not an astroid object"
        clz = node.__class__.__name__.lower()
        method_key = f'{self._method_pattern}{clz}'
        return method_key
