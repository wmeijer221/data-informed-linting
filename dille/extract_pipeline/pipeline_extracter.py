import logging
from collections.abc import MutableMapping
from copy import deepcopy
from dataclasses import dataclass
from typing import List, Optional, Tuple

import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.enriched_kwargs import EnrichedKwargs, extract_call_arguments_from_call
from dille.astroid.kwargs import Kwargs, Kwarg
from dille.astroid.node_timestamp import get_root_timestamp
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.tracing.data_tracer import DataTrace, DataTracer

logger = logging.getLogger(__name__)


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
    is_root_node: bool
    parents: list["PipelineNode"]
    children: list["PipelineNode"] | None

    def __str__(self):
        s = get_semantic_node_id(self.ast_node)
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
    imported_name: Optional[str] = None

    def __post_init__(self):
        if self.is_root_node:
            raise ValueError("`PipelineCallNodes.is_root_node` must be false.")

    def get_parent_from_keyword(self, keyword: str) -> PipelineNode:
        """Returns the parent node based on the keyword argument."""
        keywords = list(self.kwargs.keywords())
        idx = keywords.index(keyword)
        parent = self.parents[idx]
        return parent


@dataclass
class BrokenPipelineNode(PipelineNode):
    """
    Represents an area in the pipeline where our extractor failed,
    and thus couldn't continue.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(ast_node=nodes.SYNTHETIC_ROOT, is_root_node=False, parents=list(), children=None)

# TODO: Should we encode order here too? Such that fit comes before predict and such?


class PipelineExtracter(AstroidCommandHelper):
    def __init__(self, data_tracer: DataTracer, use_cache: bool = True, raise_on_exception: bool = True):
        super().__init__(invoker=self, command_prefix="_extract_trace_for_")
        self._data_tracer = data_tracer
        self._use_cache = use_cache
        self._raise_on_exception = raise_on_exception
        self._name_resolver = CallNameResolver(data_tracer, use_cache=True)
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

    def _get_from_cache(self, node: nodes.NodeNG) -> Optional[PipelineNode]:
        nodename = get_semantic_node_id(node)
        if nodename in self._all_pipelines:
            node_ = self._all_pipelines[nodename]
            return node_
        return None

    def _update_cache(self, pipeline: PipelineNode):
        nodename = get_semantic_node_id(pipeline.ast_node)
        if nodename in self._all_pipelines:
            return
        self._all_pipelines[nodename] = pipeline
        for parent in pipeline.parents:
            self._update_cache(parent)

    def extract_for(self, node: nodes.NodeNG) -> PipelineNode:
        if _is_terminal_node(node):
            return PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)
        if not self.command_exists(node):
            logger.error(
                f"Reached unsupported node of type {type(node)}, returning `BrokenPipelineNode` as the sub-pipeline of {node}"
            )
            return BrokenPipelineNode(reason=f"unsupported ({type(node).__qualname__})")
        if self._use_cache:
            pipeline = self._get_from_cache(node)
            if pipeline is not None:
                return pipeline
        try:
            pipeline = self.invoke_command(node)
        except Exception as ex:
            if self._raise_on_exception:
                raise DilleException("Could not extract pipeline for node", node) from ex
            pipeline = BrokenPipelineNode(reason=f"error ({type(ex).__qualname__})")
        if self._use_cache:
            self._update_cache(pipeline)
        return pipeline

    def _extract_trace_for_name(self, node: nodes.Name | nodes.AssignName) -> PipelineNode:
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
        if self.command_exists(source_node):
            parents = self.invoke_command(source_node)
        else:
            parents = self.extract_for(source_node)
        if isinstance(parents, PipelineNode):
            parents = [parents]
        pipeline = PipelineNode(node, is_root_node=False, parents=parents, children=None)
        return pipeline

    def _extract_trace_for_assignname(self, node: nodes.AssignName) -> PipelineNode:
        pl = self._extract_trace_for_name(node)
        return pl

    def _extract_trace_for_call(self, node: nodes.Call) -> PipelineCallNode | BrokenPipelineNode:
        try:
            kwargs: EnrichedKwargs = extract_call_arguments_from_call(node, self._data_tracer, set_defaults=False)
        except ImportError as ex:
            logger.error('Could not extract enriched kwargs', ex)
            return BrokenPipelineNode(reason='import error') 
        parents: List[PipelineNode] = list()
        for keyword in kwargs.keywords():
            args = kwargs.get(keyword)
            if isinstance(args, nodes.NodeNG):
                args = [args]
            args = (arg for arg in args if isinstance(arg, nodes.Name))
            for sub_arg in args:
                sub_pipeline = self.extract_for(sub_arg)
                parents.append(sub_pipeline)
        # NOTE: There's no reason for a try-catch here; if we managed to
        # extract the enriched kwargs, we can get the name here too.
        imported_name = self._name_resolver.resolve(node)
        pl = PipelineCallNode(
            ast_node=node,
            is_root_node=False,
            parents=parents,
            children=None,
            kwargs=kwargs,
            imported_name=imported_name
        )
        return pl

    def _extract_trace_for_subscript(self, node: nodes.Subscript) -> PipelineNode:
        sub_pipeline_of_name = self.extract_for(node.value)
        parents = [sub_pipeline_of_name]
        if isinstance(node.slice, nodes.Name):
            sub_pipeline_of_slice = self.extract_for(node.slice)
            parents.append(sub_pipeline_of_slice)
        kwargs = EnrichedKwargs(
            kwargs=Kwargs({'slice': Kwarg(node.slice)}),
            data_tracer=self._data_tracer
        )
        pl = PipelineCallNode(
            ast_node=node,
            is_root_node=False,
            parents=parents,
            children=None,
            kwargs=kwargs
        )
        return pl

    def _extract_trace_for_expr(self, node: nodes.Expr) -> PipelineNode:
        pl = self.extract_for(node.value)
        return pl

    def _extract_trace_for_list(self, node: nodes.List) -> PipelineNode:
        if all(isinstance(ele, nodes.Const) for ele in node.elts):
            pl = PipelineNode(
                ast_node=node,
                is_root_node=True,
                parents=list(),
                children=None
            )
            return pl
        return BrokenPipelineNode(reason='unsupported (non-constant List)')


def _is_terminal_node(node: nodes.NodeNG) -> bool:
    is_terminal = isinstance(node, (nodes.Const))
    return is_terminal


def build_pipeline_trace_from(
    node: nodes.NodeNG, data_tracer: DataTracer, return_extracter: bool = False
) -> PipelineNode | Tuple[PipelineNode, PipelineExtracter]:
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
