from typing import List, Tuple

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.astroid_transformer import AstroidTransformer
from dille.ast_transformation.base_transformers.body_injection_transformer import BodyInjectionTransformer
from dille.ast_transformation.node_factories import build_name, build_assign, build_assign_name
from dille.ast_transformation.types import NodeWithBody, TransformerRegistration
from dille.ast_transformation.util import NameGenerator, get_body_and_root_statement


class CallArgumentExtractor(BodyInjectionTransformer, AstroidTransformer):
    """
    Replaces all arguments in a call with assigned names,
    and creates their respective assignments. This transformation
    is applied recursively; i.e., it can deal with nested calls like
    `a = f(g(h(x='asdf')))` where each of these statements it put on a
    separate line.

    This transformer correctly handles calls within function definitions and
    other nested scopes by identifying statements in any block-level context.
    """

    def __init__(self):
        super().__init__(add_root_node_to_injection=True, purge_root_node=True)
        self.__name_generator = NameGenerator(format="__dille_call_argument_{value}")

    def get_initial_registrations(self) -> List[TransformerRegistration]:
        """Registers callbacks for AST nodes that may contain function calls."""
        body_injection_registration = self._get_body_injection_registration()
        registrations = [(nodes.Call, self.__extract_call_arguments), body_injection_registration]
        return registrations

    def __extract_call_arguments(self, node: nodes.Call) -> nodes.Call:
        """Extracts arguments from function calls and replaces the node in the parent's body."""

        node_with_body, statement_root = get_body_and_root_statement(node)
        new_statements = self.__extract_statements(node, node_with_body)
        self._register_new_nodes_and_affected_bodies(node_with_body, statement_root, new_statements)
        return node

    def __extract_statements(self, call: nodes.Call, node_with_body: NodeWithBody) -> List[nodes.NodeNG]:
        new_assignments = list()

        # Updates the positional arguments.
        for arg_idx, original_arg in enumerate(call.args):
            # If it's already a name, so there's no need to extract it.
            if not isinstance(original_arg, nodes.Name):
                new_arg_name, new_arg_assignment = self.__build_assignment(call, node_with_body, original_arg)
                call.args[arg_idx] = new_arg_name
                new_assignments.append(new_arg_assignment)

        # Updates the keyword arguments.
        for keyword in call.keywords:
            if not isinstance(keyword.value, nodes.Name):
                original_arg = keyword.value
                new_arg_name, new_kwarg_assignment = self.__build_assignment(call, node_with_body, original_arg)
                keyword.value = new_arg_name
                new_arg_name.parent = keyword
                new_assignments.append(new_kwarg_assignment)

        return new_assignments

    def __build_assignment(
        self, arg_parent: nodes.Call, node_with_body: NodeWithBody, original_arg: nodes.NodeNG
    ) -> Tuple[nodes.Name, nodes.Assign]:
        """Factory helper method for building the assignment of an argument to a named variable."""
        new_name = self.__name_generator.get_next_name()
        new_arg_name = build_name(parent=arg_parent, value=new_name)
        new_arg_assignment = build_assign(parent=node_with_body)
        new_arg_assign_name = build_assign_name(parent=new_arg_assignment, value=new_name)
        new_arg_assignment.postinit(targets=[new_arg_assign_name], value=original_arg, type_annotation=None)
        original_arg.parent = new_arg_assignment
        return new_arg_name, new_arg_assignment
