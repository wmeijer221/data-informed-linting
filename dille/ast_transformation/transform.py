from collections.abc import Sequence, Callable
from typing import Optional, List, Type, TypeVar, Union, get_args
from typing import get_origin as get_origin_type
import logging
from functools import partial

import astroid
import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.steps.origin_tracer import OriginTracer
from dille.ast_transformation.steps.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from dille.ast_transformation.steps.inplace_to_explicit_assignments import InplaceToExplicitAssignment
from dille.ast_transformation.steps.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.ast_transformation.steps.import_expander import ImportExpander
from dille.ast_transformation.steps.class_remover import ClassRemover
from dille.ast_transformation.steps.call_argument_extracter import CallArgumentExtractor
from dille.ast_transformation.steps.chain_splitter import ChainSplitter
from dille.ast_transformation.util.trace_origin_decorator import has_origin, get_origin, set_origin
from dille.ast_transformation.types import NodeNGType, TransformerRegistration, TransformerMethod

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
    __transformers: Sequence[AstroidTransformer]

    def __init__(self, transformers: Optional[Sequence[AstroidTransformer]] = None):
        if transformers is not None:
            self.__transformers = transformers
        else:
            self.__transformers = [AstroidTransformer_() for AstroidTransformer_ in DEFAULT_TRANSFORMER_TYPES]

        self.__registered_transforms: List[TransformerRegistration] = list()
        astroid.MANAGER.clear_cache()
        self.__register_transform(nodes.Module, self.__transform_module)

    def __register_initial_transforms(self):
        for transformer in self.__transformers:
            registrations = transformer.get_initial_registrations()
            for registration in registrations:
                self.__register_additional_transformer(registration)

    def __register_additional_transformer(self, registration: TransformerRegistration):
        ConcreteNodeNGType, callback = registration
        if isinstance(ConcreteNodeNGType, Type) and issubclass(ConcreteNodeNGType, nodes.NodeNG):
            # Registers a single transform.
            self.__register_transform(ConcreteNodeNGType, callback)
        else:
            # Registers a transforms for each type in the Union.
            origin_type = get_origin_type(ConcreteNodeNGType)
            if not (origin_type is Union or str(origin_type) == "<node: Union>"):
                raise ValueError(f"Expected Union[Type[NodeNG]], received {origin_type}")
            unified_types = get_args(ConcreteNodeNGType)
            for InnerConcreteNodeNGType in unified_types:
                if not issubclass(InnerConcreteNodeNGType, nodes.NodeNG):
                    raise ValueError(f"Expected Type[NodeNG], received {InnerConcreteNodeNGType}")
                self.__register_transform(InnerConcreteNodeNGType, callback)

    def __deregister_all_transforms(self):
        for node_type, callback in self.__registered_transforms:
            self.__deregister_transform(node_type, callback)

    def __register_transform(self, node_type: NodeNGType, callback: TransformerMethod):
        _callback = partial(self.__filter_callbacks, inner_callback=callback)
        self.__registered_transforms.append((node_type, _callback))
        # We ignore module transforms here, as we handle these separately
        # in the _transform_module method.
        # TODO: Revise this, such that module transforms aren't added. Currently,
        # they register too late to matter for the astroid manager.
        astroid.MANAGER.register_transform(node_type, _callback)  # type: ignore

    def __deregister_transform(self, node_type, callback):
        astroid.MANAGER.unregister_transform(node_type, callback)

    def __transform_module(self, node: nodes.Module) -> nodes.Module:
        # Registers custom transformations.
        self.__register_initial_transforms()

        # Adds option for transformers to dynamically add new transforms.
        for transformer in self.__transformers:
            # TODO: add a method to deregister existing transforms as well?
            transformer.set_register_additional_transformer_callback(self.__register_additional_transformer)

        # Forces the other nodes to be transformed.
        for idx, child in enumerate(node.body):
            # This needs to be manually overwritten as we're using a custom
            # traversal method.
            # new_child = self._apply_transforms_recursive(child)
            new_child = astroid.MANAGER.visit_transforms(child)
            assert isinstance(new_child, nodes.NodeNG)
            node.body[idx] = new_child

        # Manually the transformations on other modules, because we register.
        for ConcreteNodeType, transform_node in self.__registered_transforms:
            assert isinstance(transform_node, partial)
            # Checks if it's our own callback; ignoring it to avoid infinite recursion.
            if ConcreteNodeType is nodes.Module and transform_node.keywords['inner_callback'] != self.__transform_module:
                new_module = transform_node(node)
                assert isinstance(new_module, nodes.Module)
                node = new_module

        # Deregister transformations again
        self.__deregister_all_transforms()

        # Parsing to source and back is not ideal, but keeping the AST in
        # a correct state is really hard to do.
        source = node.as_string()
        fixed_node: nodes.Module = astroid.parse(source, node.name, node.file, apply_transforms=False)
        self.__transfer_node_origins(node, fixed_node)

        return fixed_node

    def __apply_transforms_recursive(self, node: nodes.NodeNG):
        """Recursively applies transforms to the node and its children."""
        replaced_node = astroid.MANAGER.visit_transforms(node)
        for child in node.get_children():
            # The parent node is not always set when updating the AST,
            # while astroid does check this, so we set it here.
            child.parent = node
            _ = self.__apply_transforms_recursive(child)
        return replaced_node

    def __filter_callbacks(self, node: nodes.NodeNG, inner_callback: Callable):
        result = inner_callback(node=node)
        return result

    def __transfer_node_origins(self, original_module: nodes.NodeNG, new_module: nodes.NodeNG):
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
            self.__transfer_node_origins(org_child, new_child)
