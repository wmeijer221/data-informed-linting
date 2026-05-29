from collections.abc import Sequence, Callable
from typing import Optional, List, Type, Union, get_args
from typing import get_origin as get_origin_type
import logging
from functools import partial

import astroid
import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer, TransformerRegistration
from dille.ast_transformation.steps.origin_tracer import OriginTracer
from dille.ast_transformation.steps.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from dille.ast_transformation.steps.inplace_to_explicit_assignments import InplaceToExplicitAssignment
from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.ast_transformation.steps.import_expander import ImportExpander
from dille.ast_transformation.steps.class_remover import ClassRemover
from dille.ast_transformation.steps.call_argument_extracter import CallArgumentExtractor
from dille.ast_transformation.steps.chain_splitter import ChainSplitter
from dille.ast_transformation.util.trace_origin_decorator import has_origin, get_origin, set_origin

logger = logging.getLogger(__name__)


DEFAULT_TRANSFORMER_TYPES: List[Type[AstroidTransformer]] = [
    # Doesn't transform anything, but allows us to trace the code back to the original script.
    OriginTracer,
    # Removes all self-defined functions from the code and writes their logic inline.
    SelfDefinedFunctionUnfolder,
    # Removes all inplace assignments.
    InplaceToExplicitAssignment,
    # Unrolls well-defined loops (the ones we know the length / content of).
    WellDefinedLoopUnroller,
    # Extracts all arguments from calls to resolve nesting.
    CallArgumentExtractor,
    # Expands imports such that aliases are removed.
    ImportExpander,
    # Splits function and subscript chains into separate lines.
    ChainSplitter,
    # Removes all class definitions.
    ClassRemover,
]


class MLCodeTransformer:
    _transformers: Sequence[AstroidTransformer]
    _processed: set[int] = set()

    def __init__(self, transformers: Optional[Sequence[AstroidTransformer]] = None):
        if transformers is not None:
            self._transformers = transformers
        else:
            self._transformers = [AstroidTransformer_() for AstroidTransformer_ in DEFAULT_TRANSFORMER_TYPES]

        self._registered_transforms = list()
        astroid.MANAGER.clear_cache()
        self._register_transform(nodes.Module, self._transform_module)

    def _register_all_transforms(self):
        for transformer in self._transformers:
            registrations = transformer.get_registrations()
            for registration in registrations:
                self._register_additional_transformer(registration)
            # TODO: add a method to deregister existing transforms as well?
            transformer.set_register_additional_transformer_callback(self._register_additional_transformer)

    def _register_additional_transformer(self, registration: TransformerRegistration):
        ConcreteNodeNGType, callback = registration
        if isinstance(ConcreteNodeNGType, Type) and issubclass(ConcreteNodeNGType, nodes.NodeNG):
            # Registers a single transform.
            self._register_transform(ConcreteNodeNGType, callback)
        else:
            # Registers a transforms for each type in the Union.
            origin_type = get_origin_type(ConcreteNodeNGType)
            if not (origin_type is Union or str(origin_type) == "<node: Union>"):
                raise ValueError(f"Expected Union[Type[NodeNG]], received {origin_type}")
            unified_types = get_args(ConcreteNodeNGType)
            for InnerConcreteNodeNGType in unified_types:
                if not issubclass(InnerConcreteNodeNGType, nodes.NodeNG):
                    raise ValueError(f"Expected Type[NodeNG], received {InnerConcreteNodeNGType}")
                self._register_transform(InnerConcreteNodeNGType, callback)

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
        for idx, child in enumerate(node.body):
            # This needs to be manually overwritten as we're using a custom
            # traversal method.
            # new_child = self._apply_transforms_recursive(child)
            new_child = astroid.MANAGER.visit_transforms(child)
            assert isinstance(new_child, nodes.NodeNG)
            node.body[idx] = new_child

        # Deregister transformations again
        self._deregister_all_transforms()

        # Parsing to source and back is not ideal, but keeping the AST in
        # a correct state is really hard to do.
        source = node.as_string()
        fixed_node: nodes.Module = astroid.parse(source, node.name, node.file, apply_transforms=False)
        self._transfer_node_origins(node, fixed_node)

        return fixed_node

    def _apply_transforms_recursive(self, node: nodes.NodeNG):
        """Recursively applies transforms to the node and its children."""
        replaced_node = astroid.MANAGER.visit_transforms(node)
        for child in node.get_children():
            # The parent node is not always set when updating the AST,
            # while astroid does check this, so we set it here.
            child.parent = node
            _ = self._apply_transforms_recursive(child)
        return replaced_node

    def _filter_callbacks(self, node: nodes.NodeNG, inner_callback: Callable):
        # If it's processed already, we ignore it, to avoid
        # processing it multiple times.
        if self._is_processed(node):
            return node
        result = inner_callback(node=node)
        if result is not None:
            self._mark_as_processed(node)
            self._mark_as_processed(result)
        return result

    def _is_processed(self, node: nodes.NodeNG) -> bool:
        _is_processed = (node) in self._processed
        return _is_processed

    def _mark_as_processed(self, node: nodes.NodeNG):
        self._processed.add(id(node))

    def _transfer_node_origins(self, original_module: nodes.NodeNG, new_module: nodes.NodeNG):
        """
        Does a rudimentary attempt at copying the AST origin from the transformed AST
        to the parsed AST. Assumes the two are isomorphic in terms of node types and
        child structure (ignoring "EmptyNode" object), and prints a message when that
        assumption is violated.
        """

        org_children = original_module.get_children()
        org_children = (child for child in org_children if not isinstance(child, nodes.EmptyNode))
        new_children = new_module.get_children()

        for org_child, new_child in zip(org_children, new_children):
            if type(org_child) is not type(new_child):
                logger.warning(f"Node types were not equal {type(org_child)} =/= {type(new_child)}")
                continue

            if not has_origin(org_child):
                logger.warning(f"Could not find trace for {type(org_child)} node")
                continue

            # Copies the trace from the original child to the new one.
            origin_details = get_origin(org_child)
            set_origin(new_child, origin_details)
            self._transfer_node_origins(org_child, new_child)
