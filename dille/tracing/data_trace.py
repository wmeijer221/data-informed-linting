import logging
from typing import Optional, Tuple

import astroid.nodes as nodes

from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.astroid_tools.node_to_string import node_to_string

logger = logging.getLogger(__name__)


class DataTrace:
    def __init__(self, key: Tuple[str, ...], node: nodes.NodeNG):
        self._key = key
        self._node = node
        self._trace: dict[int, nodes.NodeNG] = dict()

    def get_node(self) -> nodes.NodeNG:
        return self._node

    def get_key(self) -> Tuple[str, ...]:
        return self._key

    def add_timestamp(self, node: nodes.NodeNG):
        timestamp = get_timestamp_from(node)
        if timestamp not in self._trace:
            self._trace[timestamp] = node

    def get_properties_at(
        self, node: nodes.NodeNG, timestamp: Optional[int] = None, *, warn_if_missing: bool = True
    ) -> nodes.NodeNG | None:
        """
        Returns the latest entry before `node` (or `timestamp`). Disable `warn_if_missing` for traces that need not have
        an entry yet, such as the trace of a column that may not have been assigned on its own.
        """
        properties = self._get_properties_at(node, timestamp)
        if properties is None and warn_if_missing:
            # Logging this to be able to see how prevalent it is; and whether
            # we should just throw an error instead blaming the AST preprocessing.
            logger.warning(f"Could not find properties for node: {node_to_string(node)}")
        return properties

    def _get_properties_at(self, node: nodes.NodeNG, timestamp: int | None) -> nodes.NodeNG | None:
        # NOTE: Please don't remove or mess around with this offset. I know
        # you want to but don't. It will completely mess up canonical name resolution.
        offset_by_one = isinstance(node, nodes.AssignName)
        offset = offset = 1 if offset_by_one else 0
        if timestamp is None:
            timestamp = get_timestamp_from(node)
        last_t = None
        for ts in self._trace.keys():
            # NOTE: This assumption (>) is highly dependent on the granularity of time.
            if (ts - offset) >= timestamp:
                break
            last_t = ts
        if last_t is None:
            return None
        trace = self._trace[last_t]
        return trace

    def get_node_at(self, node: nodes.NodeNG, timestamp: Optional[int] = None) -> nodes.NodeNG | None:
        prop_node = self.get_properties_at(node, timestamp=timestamp)
        if prop_node is None:
            return None
        return prop_node
