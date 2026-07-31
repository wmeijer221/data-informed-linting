import logging
from dataclasses import dataclass
from typing import Tuple, Optional
from collections.abc import MutableMapping
from copy import deepcopy
from typing import Union, List

import astroid.nodes as nodes

from dille.astroid.node_timestamp import get_root_timestamp
from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.astroid.enriched_kwargs import extract_call_arguments_from_call, EnrichedKwargs
from dille.exceptions.dille_not_implemented import DilleNotImplementedError

logger = logging.getLogger(__name__)

SupportedNodes = Union[nodes.Call, nodes.Subscript, nodes.Name, nodes.AssignName]


def get_semantic_node_id(node: nodes.NodeNG) -> str:
    """
    Generates a semantic unique ID for the specified node.

    :param node: The node for which you want the semantic ID.
    :type node: astroid.nodes.NodeNG
    :return: semantic ID for the specified node.
    :rtype: str
    """
    s = f"{type(node).__name__}({node.lineno}:{node.end_lineno},{node.col_offset}:{node.end_col_offset})"

    if isinstance(node, nodes.Name):
        suffix = node.name
    elif isinstance(node, nodes.AssignName):
        suffix = node.name
    elif isinstance(node, nodes.Call):
        if isinstance(node.func, nodes.Name):
            suffix = node.func.name
        elif isinstance(node.func, nodes.Attribute):
            suffix = node.func.attrname
        else:
            raise ValueError(f"Unexpected type {type(node)}")
    else:
        suffix = None

    if suffix is not None:
        s = f'{s} "{suffix}"'

    return s


@dataclass
class PipelineNode:
    """Basic tree datastructure representing a pipeline."""

    ast_node: nodes.NodeNG
    parents: list["PipelineNode"]
    children: list["PipelineNode"] | None

    def __str__(self):
        s = get_semantic_node_id(self.ast_node) + "\n"
        for parent in self.parents:
            str_parent = str(parent)
            for line in str_parent.split("\n"):
                if len(line.strip()) == 0:
                    continue
                line = f"\t{line}\n"
                s += line
        return s

    def as_mapping(self) -> MutableMapping[str, "PipelineNode"]:
        my_mapping = self._as_mapping()
        my_mapping = deepcopy(my_mapping)
        return my_mapping

    def _as_mapping(self) -> MutableMapping[str, "PipelineNode"]:
        my_mapping = dict()
        my_name = get_semantic_node_id(self.ast_node)
        my_mapping[my_name] = self
        for parent in self.parents:
            parent_mapping = parent._as_mapping()
            my_mapping.update(parent_mapping)
        return my_mapping

    def add_child(self, child: "PipelineNode"):
        if self.children is None:
            self.children = list()
        self.children.append(child)


@dataclass
class PipelineCallNode(PipelineNode):
    kwargs: EnrichedKwargs

    def get_parent_from_keyword(self, keyword: str) -> PipelineNode:
        """Returns the parent node based on the keyword argument."""
        keywords = list(self.kwargs.keywords())
        idx = keywords.index(keyword)
        parent = self.parents[idx]
        return parent


class PipelineExtracter:
    def __init__(self, data_tracer: DataTracer, use_cache: bool = True):
        self._data_tracer = data_tracer
        self._use_cache = use_cache
        self._all_pipelines: MutableMapping[str, PipelineNode] = dict()

    def as_mapping(self) -> MutableMapping[str, PipelineNode]:
        """
        Extracts all of the requested pipelines
        that were previously requested.
        """
        if not self._use_cache:
            logger.warning(
                "Calling as_mapping with use_cache=False does not return any"
                "new data compared to the previously requested pipeline."
            )
        c = deepcopy(self._all_pipelines)
        return c

    def set_children(self):
        # TODO: There is some sort of bug here with caching. Even though a cached object should be used,
        # sometimes, pipelines use a new instance anyways. idk... The consequence is that the generated
        # children are inaccurate. This probably also affects the correctness of the output of as_mapping,
        # as it will point to one of the potentially multiple representatives of a particular PipelineNode.
        for node in self._all_pipelines.values():
            for parent in node.parents:
                parent.add_child(node)

    def _update_cache(self, pipeline: PipelineNode):
        nodename = get_semantic_node_id(pipeline.ast_node)
        if nodename in self._all_pipelines:
            return
        self._all_pipelines[nodename] = pipeline
        for parent in pipeline.parents:
            self._update_cache(parent)

    def _get_from_cache(self, node: nodes.NodeNG) -> Optional[PipelineNode]:
        nodename = get_semantic_node_id(node)
        if nodename in self._all_pipelines:
            node_ = self._all_pipelines[nodename]
            return node_
        return None

    def extract_for(self, node: nodes.NodeNG) -> PipelineNode | None:
        if not isinstance(node, SupportedNodes):
            logger.error(f"Reached unsupported node of type {type(node)}, returning None as the sub-pipeline of {node}")
            return None
        if self._use_cache:
            pipeline = self._get_from_cache(node)
            if pipeline is not None:
                return pipeline
        pipeline = self._extract_for(node)
        if pipeline is not None and self._use_cache:
            self._update_cache(pipeline)
        return pipeline

    def _extract_for(self, node: nodes.NodeNG) -> PipelineNode:
        trace = self._data_tracer.get_trace(node, raise_on_unsupported_node_type=False)
        if trace is None or not isinstance(trace, DataTrace):
            raise ValueError("Trace does not exist for node", node)
        # Taking the root's timestamp allows us to deal with multi-line statements.
        timestamp = get_root_timestamp(node)
        source_node = trace.get_node_at(node, timestamp=timestamp)
        if source_node is None:
            raise ValueError("Could not find source node", node)
        source_node = source_node.parent
        while isinstance(source_node, nodes.Tuple):
            source_node = source_node.parent
        if not isinstance(source_node, (nodes.Assign, nodes.AnnAssign)):
            raise ValueError(f"Cannot deal with node of type {type(source_node)}")
        source_node = source_node.value
        if source_node is None:
            raise ValueError("source_node is None with node", node)
        if isinstance(source_node, nodes.Call):
            parents = self._extract_trace_for_call(source_node)
        elif isinstance(source_node, nodes.Subscript):
            parents = self._extract_trace_for_subscript(source_node)
        else:
            # TODO: Is this check necessary, considering we do the exact same one a couple lines earlier?
            if source_node is None:
                raise ValueError("source_node is None with node", node)
            parents = self.extract_for(source_node)
        if parents is None or isinstance(parents, PipelineNode):
            parents = [parents]
        parents = [p for p in parents if p is not None]
        pipeline = PipelineNode(node, parents, children=None)
        return pipeline

    def _extract_trace_for_call(self, node: nodes.Call) -> PipelineCallNode:
        kwargs: EnrichedKwargs = extract_call_arguments_from_call(node, self._data_tracer, set_defaults=False)
        parents: List[PipelineNode] = list()
        for keyword in kwargs.keywords():
            args = kwargs.get(keyword)
            if isinstance(args, nodes.NodeNG):
                args = [args]
            args = (arg for arg in args if isinstance(arg, nodes.Name))
            for sub_arg in args:
                sub_pipeline = self.extract_for(sub_arg)
                if sub_pipeline is None:
                    continue
                parents.append(sub_pipeline)
        pl = PipelineCallNode(node, parents, children=None, kwargs=kwargs)
        return pl

    def _extract_trace_for_subscript(self, node: nodes.Subscript):
        if not isinstance(node.value, SupportedNodes):
            raise DilleNotImplementedError(f"Subscript with value node of type {type(node.value)} is not supported")
        sub_pipeline = self.extract_for(node.value)
        if sub_pipeline is None:
            raise ValueError("Sub-pipeline of subscript is None with node", node)
        pl = PipelineNode(node, [sub_pipeline], children=None)
        return pl


def build_pipeline_trace_from(
    node: nodes.NodeNG, data_tracer: DataTracer, return_extracter: bool = False
) -> None | PipelineNode | Tuple[None | PipelineNode, PipelineExtracter]:
    """
    Helper method to build a pipeline trace without
    instantiating a PipelineExtracter instance yourself.
    """
    extracter = PipelineExtracter(data_tracer=data_tracer)
    pipeline = extracter.extract_for(node=node)
    if return_extracter:
        return pipeline, extracter
    else:
        return pipeline
