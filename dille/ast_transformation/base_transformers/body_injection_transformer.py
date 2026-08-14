from collections.abc import Iterable

import astroid.nodes as nodes

from dille.ast_transformation.base_transformers.priority import PriorityLevel, transformation_priority
from dille.ast_transformation.node_factories import build_empty_node
from dille.ast_transformation.types import NodeWithBody, TransformerRegistration


class BodyInjectionTransformer:
    """
    Implements structure for the Body Element Injection design
    pattern, where subclasses create a number of nodes that must
    be injected into some encompassing ancestor node that has a
    body field.

    This pattern is quite essential in the context of Astroid
    AST transformations, stimulating the 'only work down, never
    work up' principle, where AstroidTransformers can ONLY ever
    update a node and its children, and NEVER update ancestors,
    as doing so will cause bugs. This class allows subclasses
    to exclusively consider the node they're actually interested
    in w.r.t. transformations (e.g., Call objects) and defer
    injection handling, which simplifies implementation logic
    (you don't have to search for your nodes of interest in some
    random body). In addition, if these new nodes were to be
    injected as part of your tranform-node visitor method, these
    injected elements could accidentally be overwritten by another
    visitor for the node into which the new nodes are injected.

    This class has some configurable parameters

    - `add_root_node_to_injection`: If True, the root node is added after the to-be-injected nodes.
    """

    def __init__(self, *, add_root_node_to_injection: bool, purge_root_node: bool, **kwargs):
        """
        :param reinsert_root_node: If True, the root node is added after the to-be-injected nodes.
        """
        super().__init__(**kwargs)
        self.__affected_nodes_with_bodies: set[int] = set()
        self.__root_node_to_new_statements_mapping: dict[int, list[nodes.NodeNG]] = dict()
        self.__add_root_node_to_injection = add_root_node_to_injection
        self.__purge_root_node = purge_root_node

    def _get_body_injection_registration(self) -> TransformerRegistration:
        registration = (NodeWithBody, self.__inject_created_statements)
        # TODO: Fix this type issue.
        return registration

    def _register_new_nodes_and_affected_bodies(
        self, node_with_body: NodeWithBody, statement_root: nodes.NodeNG, new_statements: Iterable[nodes.NodeNG]
    ):
        """
        Utility method that captures `_add_affected_nodes_with_bodies`
        and `_extend_root_node_to_new_statements_mapping` into one statement.
        """
        self._add_affected_nodes_with_bodies(node_with_body)
        self._extend_root_node_to_new_statements_mapping(statement_root, new_statements)

    def _add_affected_nodes_with_bodies(self, node_with_body: NodeWithBody):
        self.__affected_nodes_with_bodies.add(id(node_with_body))

    def _extend_root_node_to_new_statements_mapping(self, statement_root: nodes.NodeNG, new_statements: Iterable[nodes.NodeNG]):
        # Adds the new statements to the list of to-be-added statements,
        # which are added when the entire body is dealt with.
        root_id = id(statement_root)
        if root_id not in self.__root_node_to_new_statements_mapping:
            self.__root_node_to_new_statements_mapping[root_id] = list()
        # Removing empty nodes because it makes no sense to copy them.
        new_statements = [statement for statement in new_statements if not isinstance(statement, nodes.EmptyNode)]
        self.__root_node_to_new_statements_mapping[root_id].extend(new_statements)

    @transformation_priority(PriorityLevel.LEVEL_7)
    def __inject_created_statements(self, node: NodeWithBody) -> nodes.NodeNG:
        """
        Injects created statements into body if their call_arguments were extracted.
        """

        node_id = id(node)
        if node_id not in self.__affected_nodes_with_bodies:
            return node

        processed = set()
        success = False
        for root_id in self.__root_node_to_new_statements_mapping.keys():
            root_index = None
            for (
                idx,
                element,
            ) in enumerate(node.body):
                if id(element) == root_id:
                    root_index = idx
                    break
            # If we didnt' find it, it must be of another body.
            if root_index is None:
                continue
            # Adds the relevant nodes.
            root_node = node.body[root_index]
            statements = self.__root_node_to_new_statements_mapping[root_id]
            if self.__add_root_node_to_injection:
                # Adds the node again, as we need to run it AFTER
                # all the new statements.
                statements.append(root_node)
            inject_into_body(node, root_node, statements)
            if self.__purge_root_node:
                # Purges the original node as it's added at the end as well.
                node.body[idx] = build_empty_node(parent=node)
            processed.add(root_id)
            success = True

        assert success

        # Bookkeeping, so we don't add nodes twice.
        for ele_id in processed:
            del self.__root_node_to_new_statements_mapping[ele_id]
        self.__affected_nodes_with_bodies.remove(node_id)

        return node


def inject_into_body(node_with_body: NodeWithBody, start_statement: nodes.NodeNG, new_statements: Iterable[nodes.NodeNG]):
    """Injects statements into the body of the specified object, after the specified root node."""
    # Figure out where to put it.
    if isinstance(node_with_body, nodes.If) and start_statement not in node_with_body.body:
        body = node_with_body.orelse
    else:
        body = node_with_body.body
    # Inject statements.
    start_idx = body.index(start_statement)
    start_idx += 1
    for idx, stmt in enumerate(new_statements, start=start_idx):
        body.insert(idx, stmt)
        stmt.parent = node_with_body
