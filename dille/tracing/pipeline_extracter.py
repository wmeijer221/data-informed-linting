import logging
import inspect
from dataclasses import dataclass
from typing import Sequence

import astroid

from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.astroid.enriched_kwargs import extract_call_arguments_from_call, EnrichedKwargs
from dille.astroid.kwargs import Kwarg


logger = logging.getLogger(__name__)


def build_pipeline_trace():
    logger.info("Generating pipeline trace")
    stack = inspect.stack()
    resolve_steps = [frame_info for frame_info in stack
                     if frame_info.function in {'_resolve_property', '_calculate_property'}]
    nodes = [step.frame.f_locals['node'] for step in resolve_steps]
    return None


@dataclass
class PipelineNode:
    """Basic tree datastructure."""
    node: astroid.nodes.NodeNG
    children: list["PipelineNode"]

    def __str__(self):
        s = str(self.node) + "\n"
        for child in self.children:
            str_child = str(child)
            for line in str_child.split("\n"):
                line = f'\t{line}\n'
                s += line
        return s


class PipelineExtracter:
    def __init__(self, data_tracer: DataTracer):
        self._data_tracer = data_tracer

    def extract_for(self, node: astroid.nodes.NodeNG):
        trace = self._data_tracer.get_trace(node)
        if trace is None or not isinstance(trace, DataTrace):
            raise ValueError("Trace does not exist for node", node)
        source_node = trace.get_node_at(node)
        if source_node is None:
            raise ValueError("Could not find source node.")
        source_node = source_node.parent
        while isinstance(source_node, astroid.nodes.Tuple):
            source_node = source_node.parent
        if not isinstance(source_node, (astroid.nodes.Assign, astroid.nodes.AnnAssign)):
            raise ValueError(
                f"Cannot deal with node of type {type(source_node)}")
        source_node = source_node.value
        if isinstance(source_node, astroid.nodes.Call):
            children = self._extract_trace_for_call(source_node)
        elif isinstance(source_node, astroid.nodes.Subscript):
            children = self._extract_trace_for_subscript(source_node)
        else:
            children = self.extract_for(source_node)
        if isinstance(children, PipelineNode):
            children = [children]
        pipeline = PipelineNode(node, children)
        return pipeline

    def _extract_trace_for_call(self, node: astroid.nodes.Call):
        kwargs: EnrichedKwargs = extract_call_arguments_from_call(
            node, self._data_tracer, set_defaults=False)
        children = list()
        for keyword in kwargs.keywords():
            args = kwargs.get(keyword)
            if isinstance(args, astroid.nodes.NodeNG):
                args = [args]
            args = (arg for arg in args if isinstance(arg, astroid.nodes.Name))
            for sub_arg in args:
                sub_pipeline = self.extract_for(sub_arg)
                children.append(sub_pipeline)
        pl = PipelineNode(node, children)
        return pl

    def _extract_trace_for_subscript(self, node: astroid.nodes.Subscript):
        sub_pipeline = self.extract_for(node.value)
        return sub_pipeline
