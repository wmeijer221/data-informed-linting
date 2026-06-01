import ast
import astor
from pathlib import Path
from collections.abc import Sequence
from typing import Tuple
import tempfile

import astroid
import astroid.nodes as nodes

from dille.util.depricated import dille_deprecated
from dille.exceptions.dille_exception import DilleException
from dille.ast_transformation.old.steps.trace_decorator import ROOT_KEY
from dille.ast_transformation.old.steps.identity_tracer import IdentityTracer
from dille.ast_transformation.old.steps.import_expander import ImportExpander
from dille.ast_transformation.old.steps.chain_splitter import ChainSplitter
from dille.ast_transformation.old.steps.call_argument_extractor import CallArgumentExtractor
from dille.ast_transformation.old.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.ast_transformation.old.steps.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from dille.ast_transformation.old.steps.remove_classes import ClassRemover
from dille.ast_transformation.old.steps.extract_self_defined_functions_and_classes import (
    ExtractSelfDefinedFunctionsAndClasses,
)
from dille.ast_transformation.old.steps.inplace_assignments import InplaceToExplicitAssignment

# TODO: Replace this with the proper MLTransformer...


def _preprocess_pycode(
    pycode: str, directory: Path, transformers: Sequence[ast.NodeTransformer]
) -> Tuple[str, dict]:
    tree = ast.parse(pycode)
    for transformer in transformers:
        try:
            tree = transformer.visit(tree)
        except Exception as ex:
            raise ex

    tree = ast.fix_missing_locations(tree)
    # NOTE: uncomment the following when it crashes to see where it goes wrong.
    # with open('output.txt', 'w+') as output_file:
    #     output_file.write(ast.dump(tree, indent=4, annotate_fields=True, include_attributes=True))
    serialized_trace = serialize_node(tree)
    pycode = astor.to_source(tree)
    return pycode, serialized_trace


def __serialize_node(node: ast.AST):
    """
    Recursively serialize an AST node into a dict:
    - 'type': node type
    - 'children': list of serialized child nodes
    - 'meta': metadata stored on the node
    """
    if not isinstance(node, ast.AST):
        return node  # primitive leaf

    # Extract metadata if present
    meta = getattr(node, ROOT_KEY, None)
    # NOTE: Retrieving the new linenumbers etc. doesn't work here, as they're
    # incorrect, even if you use `ast.fix_missing_locations` first.

    children = dict()
    for field, value in ast.iter_fields(node):
        if field == ROOT_KEY:
            continue
        if not isinstance(value, ast.AST) and not (
            isinstance(value, list) and all(isinstance(ele, ast.AST) for ele in value)
        ):
            continue
        if isinstance(value, list):
            children[field] = [__serialize_node(v) for v in value]
        elif isinstance(value, ast.AST):
            children[field] = __serialize_node(value)
        # ignore other primitive fields

    res = {"__ast_type": type(node).__name__, ROOT_KEY: meta, **children}
    return res


@dille_deprecated("Should be replaced with dille.ast_transform.transform.MLCodeTransformer")
def serialize_node(node: ast.AST):
    """helper method  to serialize ast nodes."""
    res = __serialize_node(node)
    return res


@dille_deprecated("Should be replaced with dille.ast_transform.transform.MLCodeTransformer")
def preprocess_pycode(pycode: str, directory: Path, get_trace: bool = False) -> str | Tuple[str, dict]:
    # TODOforming statements like `df.dropna(inplace=True)` to become an assignment without the inplace.
    transformers = [
        # Doesn't transform anything, but allows us to trace the code back to the original script.
        IdentityTracer(),
        # Extracts function and class definitions to a seprate file
        ExtractSelfDefinedFunctionsAndClasses(
            output_path=directory.joinpath("dil_auxiliary.py")
        ),
        # Removes all self-defined functions from the code and writes their logic inline.
        SelfDefinedFunctionUnfolder(),
        # Removes all inplace assignments.
        InplaceToExplicitAssignment(),
        # Unrolls well-defined loops (the ones we know the length / content of).
        WellDefinedLoopUnroller(),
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
    ]

    pycode, serialized_trace = _preprocess_pycode(pycode, directory, transformers)
    if get_trace:
        return pycode, serialized_trace
    else:
        return pycode
