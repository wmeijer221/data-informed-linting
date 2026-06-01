from collections.abc import Sequence
from typing import Optional, List, Type, Union, Dict, get_args
from typing import get_origin as get_origin_type
import logging

import astroid
import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.transformers.origin_tracer import IdentityTracer
from dille.ast_transformation.transformers.self_defined_function_unfolder import SelfDefinedFunctionUnfolder
from dille.ast_transformation.transformers.inplace_to_explicit_assignments import InplaceToExplicitAssignment
from dille.ast_transformation.transformers.well_defined_loop_unroller import WellDefinedLoopUnroller
from dille.ast_transformation.transformers.import_expander import ImportExpander
from dille.ast_transformation.transformers.class_remover import ClassRemover
from dille.ast_transformation.transformers.call_argument_extracter import CallArgumentExtractor
from dille.ast_transformation.transformers.chain_splitter import ChainSplitter
from dille.ast_transformation.node_identity import has_identity, get_identity, set_identity
from dille.ast_transformation.types import NodeNGType, TransformerRegistration, TransformerMethod

logger = logging.getLogger(__name__)


DEFAULT_TRANSFORMER_TYPES: List[Type[AstroidTransformer]] = [
    # Doesn't transform anything, but allows us to trace the code back to the original script.
    IdentityTracer,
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

# Injection methods are prioritized, as it commonly
# causes weird bugs when a statement is injected after
# it's original contents were, e.g., copied by some
# other transformer.
_PRIORITY_TRANSFORM_METHOD_NAMES: Dict[str, int] = {
    "__inject_created_statements": 5,
    "__update_child_of_affected_nodes": 5,
    "_trace_origins": 10,
    "_assert_has_origin": -100,
}


class MLCodeTransformer:
    __transformers: Sequence[AstroidTransformer]

    def __init__(self, transformers: Optional[Sequence[AstroidTransformer]] = None):
        if transformers is not None:
            self.__transformers = transformers
        else:
            self.__transformers = [AstroidTransformer_() for AstroidTransformer_ in DEFAULT_TRANSFORMER_TYPES]

        self.__registered_transforms: Dict[NodeNGType, List[TransformerMethod]] = dict()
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
        for node_type in self.__registered_transforms.keys():
            self.__deregister_transform(node_type, self.__apply_all_transforms_on_node)
        self.__registered_transforms.clear()

    def __register_transform(self, node_type: NodeNGType, transform_method: TransformerMethod):
        if node_type not in self.__registered_transforms:
            self.__registered_transforms[node_type] = list()
            astroid.MANAGER.register_transform(node_type, self.__apply_all_transforms_on_node)  # type: ignore

        self.__registered_transforms[node_type].append(transform_method)
        # We sort methods according to priority.
        self.__registered_transforms[node_type].sort(
            key=lambda transform_method: _PRIORITY_TRANSFORM_METHOD_NAMES.get(transform_method.__name__, 0), reverse=True
        )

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
        module_transforms = self.__registered_transforms[nodes.Module]
        for transform_method in module_transforms:
            if transform_method != self.__transform_module:
                new_module = self.__apply_transform_on_node(transform_method, node)
                assert isinstance(new_module, nodes.Module)
                node = new_module

        # Deregister transformations again
        self.__deregister_all_transforms()

        # Parsing to source and back is not ideal, but keeping the AST in
        # a correct state is really hard to do.
        source = node.as_string()
        fixed_node: nodes.Module = astroid.parse(source, module_name=node.name, path=None, apply_transforms=False)
        self.__transfer_node_origins(node, fixed_node)

        return fixed_node

    def __apply_all_transforms_on_node(self, node: nodes.NodeNG) -> nodes.NodeNG:
        node_type = type(node)
        transform_methods = self.__registered_transforms[node_type]
        for transform_method in transform_methods:
            node = self.__apply_transform_on_node(transform_method, node)
        return node

    def __apply_transform_on_node(self, transform_method: TransformerMethod, node: nodes.NodeNG) -> nodes.NodeNG:
        node = transform_method(node=node)
        return node

    def __transfer_node_origins(self, original_module: nodes.NodeNG, new_module: nodes.NodeNG):
        """
        Does a rudimentary attempt at copying the AST origin from the transformed AST
        to the parsed AST. Assumes the two are isomorphic in terms of node types and
        child structure (ignoring "EmptyNode" object), and prints a message when that
        assumption is violated.
        """

        if has_identity(original_module):
            # Copies the trace from the original child to the new one.
            origin_details = get_identity(original_module)
            set_identity(new_module, origin_details)

        org_children = original_module.get_children()
        org_children = (child for child in org_children if not isinstance(child, nodes.EmptyNode))
        new_children = new_module.get_children()

        for org_child, new_child in zip(org_children, new_children):
            if type(org_child) is not type(new_child):
                logger.warning(f"Node types were not equal {type(org_child)} =/= {type(new_child)}")
                continue

            self.__transfer_node_origins(org_child, new_child)
