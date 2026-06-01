import ast
from typing import Tuple

from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes


class ImportExpander(ast.NodeTransformer):
    """Expands imports such that aliases are removed, and all
    references to imported entities are extended.

    For example `from sklearn.preprocessing import StandardScaler as Scaler; ss = Scaler()`
    is transformed to `import sklearn.preprocessing; ss = sklearn.preprocessing.StandardScaler()`
    """

    def __init__(self):
        super().__init__()
        self._alias_map: dict[ast.alias | Tuple[str, ast.alias]] = dict()

    @trace_new_nodes
    def visit_Import(self, node):
        new_aliases = {alias.asname: alias.name for alias in node.names}
        self._alias_map.update(new_aliases)
        new_imports = ast.Import(names=[ast.alias(imp.name) for imp in node.names])
        return new_imports

    @trace_new_nodes
    def visit_ImportFrom(self, node):
        new_aliases = dict()
        for alias in node.names:
            fullname = f"{node.module}.{alias.name}"
            key = alias.asname if alias.asname is not None else alias.name
            new_aliases[key] = fullname
        self._alias_map.update(new_aliases)
        new_import = ast.Import(names=[ast.alias(node.module)])
        return new_import

    @trace_new_nodes
    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load) and node.id in self._alias_map:
            # Replaces the name when it's being used, not when it's being assigned.
            fullname = self._alias_map[node.id]
            new_name = ast.Name(id=fullname, ctx=ast.Load())
            return new_name
        elif isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in self._alias_map:
            # This means the import is overwritten; bad programming, but certainly possible.
            del self._alias_map[node.id]
        return node
