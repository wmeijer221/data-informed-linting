import astroid.nodes as nodes
from typing import Dict

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin


_IS_PROCESSED_FLAG = "__dille_is_processed_by_import_expander"


class ImportExpander(AstroidTransformer):
    """
    Expands imports such that aliases are removed, and all
    references to imported entities are extended.

    For example `from sklearn.preprocessing import StandardScaler as Scaler; ss = Scaler()`
    is transformed to `import sklearn.preprocessing; ss = sklearn.preprocessing.StandardScaler()`
    """

    def __init__(self):
        self._alias_map: Dict[str, str] = dict()

    def get_registrations(self):
        return [
            (nodes.Import, self.visit_import),
            (nodes.ImportFrom, self.visit_import_from),
            (nodes.Name, self.visit_name),
        ]

    @link_new_nodes_to_origin
    def visit_import(self, node: nodes.Import):
        new_aliases = {alias[1]: alias[0] for alias in node.names if alias[1] is not None}
        self._alias_map.update(new_aliases)

        # Remove aliases from the import statement itself
        new_names = [(alias[0], None) for alias in node.names]
        node.names = new_names
        return node

    @link_new_nodes_to_origin
    def visit_import_from(self, node: nodes.ImportFrom):
        new_aliases = dict()
        for name, asname in node.names:
            fullname = f"{node.modname}.{name}"
            key = asname if asname is not None else name
            new_aliases[key] = fullname
        self._alias_map.update(new_aliases)

        # Convert 'from x import y as z' to 'import x'
        new_import = nodes.Import(
            names=[(node.modname, None)],
            lineno=node.lineno,
            col_offset=node.col_offset,
            parent=node.parent,
            end_lineno=node.end_lineno,
            end_col_offset=node.end_col_offset,
        )

        # Replace the node in the parent body
        if hasattr(node.parent, "body") and isinstance(node.parent.body, list):
            try:
                idx = node.parent.body.index(node)
                node.parent.body[idx] = new_import
            except ValueError:
                pass

        return new_import

    @link_new_nodes_to_origin
    def visit_name(self, node: nodes.Name):
        # Necessary guard to prevent infinite recursion when the imported object has
        # the same name as its corresponding library... Looking at you, tqdm...
        if hasattr(node, _IS_PROCESSED_FLAG):
            return node

        if node.name in self._alias_map:
            fullname = self._alias_map[node.name]

            # Create an attribute chain for the fullname
            parts = fullname.split(".")
            # TODO: Use the node factory here.
            new_node = nodes.Name(
                name=parts[0],
                lineno=node.lineno,
                col_offset=node.col_offset,
                parent=node.parent,
                end_lineno=node.end_lineno,
                end_col_offset=node.end_col_offset,
            )

            setattr(new_node, _IS_PROCESSED_FLAG, True)

            for part in parts[1:]:
                parent = new_node
                new_node = nodes.Attribute(
                    attrname=part,
                    lineno=node.lineno,
                    col_offset=node.col_offset,
                    parent=node.parent,
                    end_lineno=node.end_lineno,
                    end_col_offset=node.end_col_offset,
                )
                new_node.postinit(expr=parent)

            # Replace the node in the parent
            self._replace_node(node, new_node)
            return new_node

        return node

    def _replace_node(self, old_node: nodes.NodeNG, new_node: nodes.NodeNG):
        """Helper to replace a node in its parent."""
        parent = old_node.parent
        if parent is None:
            return

        for field, value in parent.__dict__.items():
            if value is old_node:
                setattr(parent, field, new_node)
                return
            elif isinstance(value, list):
                if old_node in value:
                    idx = value.index(old_node)
                    value[idx] = new_node
                    return
            elif isinstance(value, tuple):
                if old_node in value:
                    new_list = list(value)
                    idx = new_list.index(old_node)
                    new_list[idx] = new_node
                    setattr(parent, field, tuple(new_list))
                    return
