from __future__ import annotations

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs
from dille.base.checker_state import CheckerState


class NodeKwargResolver:
    """Builds and caches enriched keyword arguments for supported Astroid nodes."""

    def __init__(self, state: CheckerState):
        self._state = state
        self._cache: dict[nodes.NodeNG, dict[bool, EnrichedKwargs]] = dict()

    def get(self, node: nodes.Call | nodes.Subscript | nodes.Attribute, *, set_defaults: bool = True) -> EnrichedKwargs:
        """
        Return enriched keyword arguments for a call or subscript node, or for a column that is read as an attribute (e.g.,
        `df.a`), which has those of its subscript (`df["a"]`).
        """
        node_cache = self._cache.get(node)
        if node_cache is None:
            node_cache = dict()
            self._cache[node] = node_cache

        if set_defaults in node_cache:
            kwargs = node_cache[set_defaults]
            return kwargs

        kwargs = build_enriched_kwargs(node, self._state, set_defaults)
        node_cache[set_defaults] = kwargs
        return kwargs
