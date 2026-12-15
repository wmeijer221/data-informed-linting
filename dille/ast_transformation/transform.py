import ast
from collections.abc import Sequence
from pathlib import Path
from typing import Tuple

import astor

from dille.ast_transformation.source_map import SourceMap, build_source_map, get_source_map_path
from dille.ast_transformation.steps.call_argument_extractor import CallArgumentExtractor
from dille.ast_transformation.steps.chain_splitter import ChainSplitter
from dille.ast_transformation.steps.expression_to_assignment import ExpressionToAssignment
from dille.ast_transformation.steps.extract_self_defined_functions_and_classes import ExtractSelfDefinedFunctionsAndClasses
from dille.ast_transformation.steps.identity_tracer import IdentityTracer
from dille.ast_transformation.steps.import_expander import ImportExpander
from dille.ast_transformation.steps.inplace_assignments import InplaceToExplicitAssignment
from dille.ast_transformation.steps.remove_classes import ClassRemover
from dille.ast_transformation.steps.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from dille.ast_transformation.steps.trace_decorator import trace_untraced_nodes
from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.exceptions.decorator import raise_as
from dille.exceptions.safe import safe
from dille.util.dille_file_names import dille_file_name

# The module that the self-defined functions and classes are extracted to.
_AUXILIARY_MODULE_FILE_NAME = "auxiliary.py"


class ASTPreprocessingError(Exception):
    """Raised when the AST preprocessing fails with an exception."""


@safe
@raise_as(ASTPreprocessingError)
def preprocess_pyfile(input_path: Path, output_path: Path) -> None:
    """
    Transforms the Python file at `input_path` and writes the transformed code to `output_path`. The source
    map, which traces the transformed code back to the input file, is written next to it (see
    `get_source_map_path`), as are auxiliary files (e.g., the extracted self-defined functions).
    """
    with open(input_path, "r", encoding="utf-8") as input_file:
        pycode = input_file.read()
    transformed_pycode, source_map = preprocess_pycode(pycode, output_path.parent)
    with open(output_path, "w+", encoding="utf-8") as output_file:
        output_file.write(transformed_pycode)
    source_map.save(get_source_map_path(output_path))


def preprocess_pycode(pycode: str, directory: Path) -> Tuple[str, SourceMap]:
    """
    Transforms the Python code to the canonical form that the analysis expects. If `get_trace` is set,
    it also returns the source map that traces the transformed code back to the original code.
    """
    transformers = [
        # Doesn't transform anything, but allows us to trace the code back to the original script.
        IdentityTracer(),
        # Extracts function and class definitions to a seprate file
        ExtractSelfDefinedFunctionsAndClasses(output_path=directory.joinpath(dille_file_name(_AUXILIARY_MODULE_FILE_NAME))),
        # Removes all self-defined functions from the code and writes their logic inline.
        SelfDefinedFunctionUnfolder(),
        # Unrolls well-defined loops (the ones we know the length / content of). This precedes the
        # in-place step, which would turn an in-place call on the loop variable, which changes the
        # element, into an assignment of the loop variable, which doesn't (#180).
        WellDefinedLoopUnroller(),
        # Removes all inplace assignments.
        InplaceToExplicitAssignment(),
        # Extracts all arguments from calls to resolve nesting.
        qae1 := CallArgumentExtractor(),
        # Expands all imports, removing alias usage and import from clauses.
        ImportExpander(),
        # Splits function and subscript chains into separate lines.
        ChainSplitter(),
        # We call the argument extractor again, because the chain spliter sometimes
        # reveals new targets.
        CallArgumentExtractor(qae1.counter),
        # Remove self-defined classes
        ClassRemover(),
        # Removes all expressions
        ExpressionToAssignment(),
    ]

    pycode, tree = _preprocess_pycode(pycode, transformers)

    source_map = build_source_map(tree, pycode)
    return pycode, source_map


def _preprocess_pycode(pycode: str, transformers: Sequence[ast.NodeTransformer]) -> Tuple[str, ast.AST]:
    tree = ast.parse(pycode)
    for transformer in transformers:
        tree = transformer.visit(tree)
        # Traces the nodes created by transformation steps (or parts thereof) without a trace decorator.
        trace_untraced_nodes(tree, context=None, traced_by=type(transformer).__name__)

    tree = ast.fix_missing_locations(tree)
    pycode = astor.to_source(tree)
    return pycode, tree
