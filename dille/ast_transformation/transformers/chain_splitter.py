from typing import Union, TypeAlias, List

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer, TransformerRegistration
from dille.ast_transformation.base_transformers.body_injection_transformer import BodyInjectionTransformer
from dille.ast_transformation.base_transformers.child_injection_transformer import ChildInjectionTransformer
from dille.ast_transformation.node_factories import build_assign, build_assign_name, build_name
from dille.ast_transformation.util import NameGenerator, get_body_and_root_statement

_ChainNode: TypeAlias = Union[nodes.Call, nodes.Subscript]


class ChainSplitter(BodyInjectionTransformer, ChildInjectionTransformer, AstroidTransformer):
    """
    Transformer module that splits chains of subscripts, attribute and function calls.
    For example, statements like `x = q.att1.att2.a()` are transformed to the multi-liner
    `_dilc_0 = q.attr1.attr2; x = _dilc_0.a()` thus splitting the logic across multiple lines.

    Note: it exclusively does this when the chain's parent node is an
    expression or an assignment other cases (e.g., in function calls) are ignored.
    """

    def __init__(self):
        super().__init__(add_root_node_to_injection=True, purge_root_node=True)
        self.__name_generator = NameGenerator(format="__dille_chain_{value}")

    def get_initial_registrations(self) -> List[TransformerRegistration]:
        """Registers callbacks for AST nodes that may contain chains."""
        __update_child_of_affected_nodes = self._get_update_child_of_affected_nodes_method()
        body_injection_registration = self._get_body_injection_registration()
        registrations = [
            body_injection_registration,
            (_ChainNode, __update_child_of_affected_nodes),
            (_ChainNode, self.__register_chain_to_split),
        ]
        return registrations

    def __register_chain_to_split(self, node: _ChainNode) -> _ChainNode:
        assert node.parent is not None

        # We only care if this statement is actively being chained on.
        if (
            not isinstance(node.parent, (_ChainNode, nodes.Attribute))
            # TODO: We need something like the following to have this
            # transformer not react to nested function calls.
            # or not (isinstance(node.parent, nodes.Call) and node.parent.func == node)
            # or not (isinstance(node.parent, nodes.Subscript) and node.parent.value == node)
        ):
            return node

        original_parent = node.parent

        # Builds new assignment for the encapsulating body.
        node_with_body, statement_root = get_body_and_root_statement(node)
        new_assignment = build_assign(parent=node_with_body)
        new_name = self.__name_generator.get_next_name()
        new_assign_name = build_assign_name(parent=new_assignment, value=new_name)
        new_assignment.postinit(targets=[new_assign_name], value=node, type_annotation=None)
        node.parent = new_assignment
        self._register_new_nodes_and_affected_bodies(node_with_body, statement_root, [new_assignment])

        # Builds new to-be-used name in the parent object.
        new_name_node = build_name(parent=nodes.SYNTHETIC_ROOT, value=new_name)
        self._register_child_replacement(original_parent, node, new_name_node)

        # Adds listeners for node types we currently don't know about.
        if not isinstance(original_parent, _ChainNode):
            transform_method = self._get_update_child_of_affected_nodes_method()
            new_registration = (type(original_parent), transform_method)
            self._register_additional_transformer(new_registration)

        return node
