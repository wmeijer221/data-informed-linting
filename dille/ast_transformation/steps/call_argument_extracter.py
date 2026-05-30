from typing import List

import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.body_injection_transformer import BodyInjectionTransformer
from dille.ast_transformation.types import NodeWithBody
from dille.ast_transformation.util.node_factory import build_name, build_assign, build_assign_name
from dille.ast_transformation.util.body import get_body_and_root_statement_through_assignmentlike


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
        self._name_counter: int = 0

    def get_initial_registrations(self):
        """Registers callbacks for AST nodes that may contain function calls."""
        return [
            (nodes.Call, self._extract_call_arguments),
            self._get_body_injection_registration()
        ]

    def _extract_call_arguments(self, node: nodes.Call):
        """Extracts arguments from function calls and replaces the node in the parent's body."""

        node_with_body, statement_root = get_body_and_root_statement_through_assignmentlike(node)
        new_statements = self._extract_statements(node, node_with_body)
        self._register_new_nodes_and_affected_bodies(node_with_body, statement_root, new_statements)
        return node

    def _extract_statements(self, call: nodes.Call, node_with_body: NodeWithBody) -> List[nodes.NodeNG]:
        new_assignments = list()

        # Updates the positional arguments.
        for arg_idx, original_arg in enumerate(call.args):
            # If it's already a name, so there's no need to extract it.
            if not isinstance(original_arg, nodes.Name):
                new_arg_name, new_arg_assignment = self._build_assignment(call, node_with_body, original_arg)
                call.args[arg_idx] = new_arg_name
                new_assignments.append(new_arg_assignment)

        # Updates the keyword arguments.
        for keyword in call.keywords:
            if not isinstance(keyword.value, nodes.Name):
                original_arg = keyword.value
                new_arg_name, new_kwarg_assignment = self._build_assignment(call, node_with_body, original_arg)
                keyword.value = new_arg_name
                new_arg_name.parent = keyword
                new_assignments.append(new_kwarg_assignment)

        return new_assignments

    def _build_assignment(self, arg_parent: nodes.Call, node_with_body: NodeWithBody, original_arg: nodes.NodeNG):
        """Factory helper method for building the assignment of an argument to a named variable."""
        new_name = self._next_name()
        new_arg_name = build_name(parent=arg_parent, value=new_name)
        new_arg_assignment = build_assign(parent=node_with_body)
        new_arg_assign_name = build_assign_name(parent=new_arg_assignment, value=new_name)
        new_arg_assignment.postinit(targets=[new_arg_assign_name], value=original_arg, type_annotation=None)
        original_arg.parent = new_arg_assignment
        return new_arg_name, new_arg_assignment

    def _next_name(self) -> str:
        """Generates a unique variable name to avoid collisions."""
        name = f"_dil_cae_{self._name_counter}"
        self._name_counter += 1
        return name
