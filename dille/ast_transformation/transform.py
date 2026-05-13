from collections.abc import Sequence, Callable
from typing import Optional
import logging
from functools import partial
from pathlib import Path

import astroid
import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.steps.identity_tracer import IdentityTracer
from dille.ast_transformation.steps.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from dille.ast_transformation.steps.inplace_to_explicit_assignments import InplaceToExplicitAssignment
from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.ast_transformation.steps.import_expander import ImportExpander
from dille.ast_transformation.steps.class_remover import ClassRemover
from dille.ast_transformation.steps.call_argument_extracter import CallArgumentExtractor
from dille.ast_transformation.steps.chain_splitter import ChainSplitter

logger = logging.getLogger(__name__)

_IS_PROCESSED_ATTR = "__dille_ast_processed"


class MLCodeTransformer:
    _transformers: Sequence[AstroidTransformer]

    def __init__(self, transformers: Optional[Sequence[AstroidTransformer]] = None):
        if transformers is not None:
            self._transformers = transformers
        else:
            self._transformers = [
                # Doesn't transform anything, but allows us to trace the code back to the original script.
                IdentityTracer(),
                # Removes all self-defined functions from the code and writes their logic inline.
                SelfDefinedFunctionUnfolder(),
                # Removes all class definitions.
                ClassRemover(),
                # Removes all inplace assignments.
                InplaceToExplicitAssignment(),
                # Expands imports such that aliases are removed.
                ImportExpander(),
                # Unrolls well-defined loops (the ones we know the length / content of).
                WellDefinedLoopUnroller(),
                # Extracts all arguments from calls to resolve nesting.
                CallArgumentExtractor(),
                # Splits function and subscript chains into separate lines.
                ChainSplitter(),
            ]
        self._registered_transforms = list()
        astroid.MANAGER.clear_cache()
        self._register_transform(nodes.Module, self._transform_module)
        # I'm not sure this is the right wayt o do this

    def _register_all_transforms(self):
        for t in self._transformers:
            registrations = t.get_registrations()
            for node_type, callback in registrations:
                self._register_transform(node_type, callback)

    def _deregister_all_transforms(self):
        for node_type, callback in self._registered_transforms:
            self._deregister_transform(node_type, callback)

    def _register_transform(self, node_type, callback):
        _callback = partial(self._filter_callbacks, inner_callback=callback)
        astroid.MANAGER.register_transform(node_type, _callback)  # type: ignore
        self._registered_transforms.append((node_type, _callback))

    def _deregister_transform(self, node_type, callback):
        astroid.MANAGER.unregister_transform(node_type, callback)

    def _transform_module(self, node: nodes.Module):
        # Recursion guard.
        if self._mark_as_processed(node):
            return node
        self._mark_as_processed(node)
        # Registers custom transformations.
        self._register_all_transforms()
        
        # Forces the other nodes to be transformed.
        for child in node.body:
            self._apply_transforms_recursive(child)
            
        # Deregister transformations again
        self._deregister_all_transforms()
        # TODO: We're currently dumping the code to string
        # and then reloading it because the line numbers etc.
        # are broken after rewriting. This is probably not the
        # best way to implement this, but ensuring correctness
        # while transforming is a quite complex task.
        source = node.as_string()
        fixed_module = astroid.parse(source, node.name, node.file)
        return fixed_module

    def _apply_transforms_recursive(self, node: nodes.NodeNG):
        """Recursively applies transforms to the node and its children."""
        astroid.MANAGER.visit_transforms(node)
        for child in node.get_children():
            self._apply_transforms_recursive(child)

    def _filter_callbacks(self, node: nodes.NodeNG, inner_callback: Callable):
        # If it's processed already, we ignore it, to avoid
        # processing it multiple times.
        result = inner_callback(node=node)
        if result is not None:
            self._mark_as_processed(result)
        return result

    def _is_processed(self, node: nodes.NodeNG) -> bool:
        _is_processed = getattr(node, _IS_PROCESSED_ATTR, False)
        return _is_processed

    def _mark_as_processed(self, node: nodes.NodeNG):
        setattr(node, _IS_PROCESSED_ATTR, True)
