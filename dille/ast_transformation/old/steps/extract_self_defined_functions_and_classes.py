import ast
from pathlib import Path

from dille.ast_transformation.old.steps.trace_decorator import trace_new_nodes


class ExtractSelfDefinedFunctionsAndClasses(ast.NodeTransformer):
    """
    Copies self-defined functions and classes to a seprate file,
    and imports that file in the original script.
    """

    def __init__(self, output_path: Path):
        self._output_path = output_path
        self._imports = list()
        self._definitions = list()
        super().__init__()

    @trace_new_nodes
    def visit_Module(self, node: ast.Module):
        node = self.generic_visit(node)
        if len(self._definitions) > 0:
            extra_import = ast.ImportFrom(
                module=self._output_path.stem,
                names=[ast.alias(entry.name) for entry in self._definitions],
                level=0,
            )
            node.body = [extra_import, *node.body]
            self._output_results()
        return node

    @trace_new_nodes
    def generic_visit(self, node):
        if isinstance(
            node,
            (
                ast.FunctionDef,
                ast.ClassDef,
                ast.AsyncFunctionDef,
            ),
        ):
            self._definitions.append(node)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            self._imports.append(node)

        res = super().generic_visit(node)
        return res

    def _output_results(self):
        lines = [*self._imports, *self._definitions]
        # print(lines)
        export_module = ast.Module(body=lines, type_ignores=[])
        ast.fix_missing_locations(export_module)
        output = ast.unparse(export_module)
        # print(self._output_path)
        with open(self._output_path, "w+") as output_file:
            output_file.write(output)
