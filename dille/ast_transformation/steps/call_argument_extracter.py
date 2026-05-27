from typing import List

import astroid.nodes as nodes

from dille.ast_transformation.astroid_transformer import AstroidTransformer
from dille.ast_transformation.util.trace_origin_decorator import link_new_nodes_to_origin
from dille.ast_transformation.util.node_factory import build_name, build_assign, build_assign_name, build_empty_node
from dille.ast_transformation.util.body import NodeWithBody, inject_into_body, get_body_and_root_statement


class CallArgumentExtractor(AstroidTransformer):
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
        self._name_counter: int = 0
        self._processed_call_nodes: set[int] = set()
        self._affected_nodes_with_bodies: set[int] = set()
        self._root_node_to_new_statements_mapping: dict[int, list[nodes.NodeNG]] = dict()

    def get_registrations(self):
        """Registers callbacks for AST nodes that may contain function calls."""
        registrations: List = [
            (nodes.Call, self._extract_call_arguments),
        ]
        for ele in [
            nodes.Module,
            nodes.FunctionDef,
            nodes.ClassDef,
            nodes.If,
            nodes.For,
            nodes.While,
            nodes.Try,
            nodes.TryStar,
            nodes.With,
        ]:
            registrations.append((ele, self._inject_created_statements))
        return registrations

    def _inject_created_statements(self, node: NodeWithBody):
        """
        Purges statements from the body if their call_arguments were extracted.
        if we don't do this, the statement will be added twice: before and after
        the created variable assignments.
        """

        node_id = id(node)
        if node_id not in self._affected_nodes_with_bodies:
            return node

        for root_id in self._root_node_to_new_statements_mapping.keys():
            root_index = None
            for idx, element, in enumerate(node.body):
                if id(element) == root_id:
                    root_index = idx
                    break
            # If we didnt' find it, it must be of another body.
            if root_index is None:
                continue
            # Adds the relevant nodes.
            root_node = node.body[root_index]
            statements = self._root_node_to_new_statements_mapping[root_id]
            # Adds the node again, as we need to run it AFTER
            # all the new statements.
            statements.append(root_node)
            inject_into_body(node, root_node, statements)
            # Purges the original node as it's added at the end as well.
            node.body[idx] = build_empty_node(parent=node)
            # Bookkeeping, so we don't add them twice.
            self._root_node_to_new_statements_mapping[root_id].clear()

        return node

    @link_new_nodes_to_origin
    def _extract_call_arguments(self, node: nodes.Call):
        """Extracts arguments from function calls and replaces the node in the parent's body."""

        if id(node) in self._processed_call_nodes:
            return node

        node_with_body, statement_root = get_body_and_root_statement(node)

        # Builds new statements.
        new_statements = self._extract_statements(node, node_with_body)

        # Adds the new statements to the list of to-be-added statements,
        # which are added when the entire body is dealt with.
        root_id = id(statement_root)
        if root_id not in self._root_node_to_new_statements_mapping:
            self._root_node_to_new_statements_mapping[root_id] = list()
        self._root_node_to_new_statements_mapping[root_id].extend(new_statements)

        self._affected_nodes_with_bodies.add(id(node_with_body))
        self._processed_call_nodes.add(id(node))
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
