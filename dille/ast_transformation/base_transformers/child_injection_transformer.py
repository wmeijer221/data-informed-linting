from typing import Tuple, List

import astroid.nodes as nodes

from dille.ast_transformation.types import TransformerMethod
from dille.ast_transformation.base_transformers.priority import transformation_priority, PriorityLevel


class ChildInjectionTransformer:
    """
    Class that's very similar to `BodyInjectionTransformer`,
    however, with a key difference being that we don't know what
    type of object we're injecting the child into.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.__affected_node_to_new_child_mapping: dict[int, List[Tuple[nodes.NodeNG, nodes.NodeNG]]] = dict()

    def _get_update_child_of_affected_nodes_method(self) -> TransformerMethod:
        return self.__update_child_of_affected_nodes

    def _register_child_replacement(self, affected_parent: nodes.NodeNG, old_child: nodes.NodeNG, new_child: nodes.NodeNG):
        affected_node_id = id(affected_parent)
        if affected_node_id not in self.__affected_node_to_new_child_mapping:
            self.__affected_node_to_new_child_mapping[affected_node_id] = list()
        new_entry = (old_child, new_child)
        self.__affected_node_to_new_child_mapping[affected_node_id].append(new_entry)

    @transformation_priority(PriorityLevel.LEVEL_8)
    def __update_child_of_affected_nodes(self, node: nodes.NodeNG) -> nodes.NodeNG:
        if id(node) not in self.__affected_node_to_new_child_mapping:
            return node

        success = False
        replacements = self.__affected_node_to_new_child_mapping[id(node)]
        fields = [*node._astroid_fields, *node._other_fields, *node._other_other_fields]

        for old_node, new_node in replacements:
            for attrname in fields:
                value = getattr(node, attrname)
                if value is old_node:
                    # Overwrites it when a regular attribute
                    setattr(node, attrname, new_node)
                    success = True
                    break
                elif isinstance(value, list):
                    # Injects it when it isn't.
                    for index, item in enumerate(value):
                        if item is old_node:
                            value[index] = new_node
                            success = True
                            break
                    if success:
                        break
            assert success
            new_node.parent = node

        # Clean up
        del self.__affected_node_to_new_child_mapping[id(node)]
        # TODO: when the dict is empty, there's no need to continue listening
        # for a particular node, so we could potentially remove it?

        return node
