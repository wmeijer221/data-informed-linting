import logging
from collections.abc import Generator, MutableMapping
from dataclasses import dataclass, field
from functools import cache
from typing import List, Optional, Tuple

import astroid.nodes as nodes

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.node_timestamp import get_statement_timestamp
from dille.astroid_tools.node_to_string import node_to_string
from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.exceptions.dille_exception import DilleException
from dille.tracing.data_tracer import DataTraceKey
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)

# NOTE: For all dataclasses in this module, we disable generating the
# `repr` methods for anything that contains PipelineNode (i.e., parents, children, etc.),
# as not doing this makes calling the repr method problematically slow, which significantly
# obstructs the debugability of this module.


@dataclass(kw_only=True, eq=False)
class PipelineNode:
    """Basic tree datastructure representing a pipeline."""

    ast_node: nodes.NodeNG
    is_root_node: bool
    parents: list["PipelineNode"] = field(repr=False)
    children: list["PipelineNode"] | None = field(repr=False)

    def __str__(self):
        s = node_to_string(self.ast_node)
        return s

    def as_mapping(self) -> MutableMapping[str, "PipelineNode"]:
        visited = set()
        my_mapping = self._generate_pipeline(visited)
        my_mapping = {key: value for key, value in my_mapping}
        return my_mapping

    def _generate_pipeline(self, visited: set) -> Generator[Tuple[str, "PipelineNode"], None, None]:
        if id(self) in visited:
            return
        visited.add(id(self))
        yield str(self), self
        for parent in self.parents:
            yield from parent._generate_pipeline(visited)

    def add_child(self, child: "PipelineNode"):
        if self.children is None:
            self.children = list()
        # We use id here because we only need to identify whether the exact object
        # is the same. Using `==` would start comparing the entire object, which is
        # problematically slow.
        is_new_child = all(id(child) != id(reg) for reg in self.children)
        if is_new_child:
            self.children.append(child)


@dataclass(kw_only=True, eq=False)
class PipelineCallNode(PipelineNode):
    kwargs: EnrichedKwargs
    keyword_to_parent_mapping: dict[str, PipelineNode] = field(repr=False)
    imported_name: Optional[str] = None

    def __post_init__(self):
        if self.is_root_node:
            raise ValueError("`PipelineCallNodes.is_root_node` must be false.")

    def get_parent_from_keyword(self, keyword: str) -> PipelineNode | None:
        """Returns the parent node based on the keyword argument."""
        if keyword in self.keyword_to_parent_mapping:
            return self.keyword_to_parent_mapping[keyword]
        else:
            return None


@dataclass(kw_only=True, eq=False)
class BrokenPipelineNode(PipelineNode):
    """
    Represents an area in the pipeline where our extractor failed,
    and thus couldn't continue.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(ast_node=nodes.SYNTHETIC_ROOT, is_root_node=False, parents=list(), children=None)


class PipelineExtracter(AstroidCommandHelper[PipelineNode]):
    def __init__(self, state: CheckerState, use_cache: bool = True, raise_on_exception: bool = True):
        super().__init__(invoker=self, command_prefix="_extract_trace_for_")
        self._state = state
        self._use_cache = use_cache
        self._raise_on_exception = raise_on_exception
        self._all_nodes: dict[Tuple[str, Tuple[Tuple, ...]], PipelineNode] = dict()

    def get_all_pipeline_nodes(self) -> list[PipelineNode]:
        res = list(self._all_nodes.values())
        return res

    def set_children(self):
        for node in self._all_nodes.values():
            for parent in node.parents:
                parent.add_child(node)

    def _get_from_cache(self, node: nodes.NodeNG, **kwargs) -> Optional[PipelineNode]:
        nodename = node_to_string(node)
        kwarg_key = tuple((key, value) for key, value in kwargs.items())
        key = (nodename, kwarg_key)
        if key in self._all_nodes:
            node_ = self._all_nodes[key]
            return node_
        return None

    def _update_cache(self, node: nodes.NodeNG, pipeline: PipelineNode, **kwargs):
        nodename = node_to_string(node)
        kwarg_key = tuple((key, value) for key, value in kwargs.items())
        key = (nodename, kwarg_key)
        self._all_nodes[key] = pipeline

    def extract_for(self, node: nodes.NodeNG, **kwargs) -> PipelineNode:
        if not self._use_cache:
            pipeline = self._extract_for(node, **kwargs)
            return pipeline
        pipeline = self._get_from_cache(node, **kwargs)
        if pipeline is not None:
            return pipeline
        pipeline = self._extract_for(node, **kwargs)
        self._update_cache(node, pipeline, **kwargs)
        return pipeline

    def _extract_for(self, node: nodes.NodeNG, **kwargs) -> PipelineNode:
        if not self.command_exists(node):
            logger.error(
                f"Reached unsupported node of type {type(node)}, returning `BrokenPipelineNode` as the sub-pipeline of {node}"
            )
            return BrokenPipelineNode(reason=f"unsupported ({type(node).__qualname__})")
        try:
            pipeline = self.invoke_command(node, **kwargs)
        except Exception as ex:
            if self._raise_on_exception:
                raise DilleException("Could not extract pipeline for node", node) from ex
            pipeline = BrokenPipelineNode(reason=f"error ({type(ex).__qualname__})")
        # Update parental lines.
        for parent in pipeline.parents:
            parent.add_child(pipeline)
        return pipeline

    def _extract_trace_for_assignname(self, node: nodes.AssignName, **kwargs) -> PipelineNode:
        pl = self._extract_trace_for_name(node)
        return pl

    def _extract_trace_for_name(self, node: AstroidName, **kwargs) -> PipelineNode:
        trace_keys = self._state.data_tracer.get_key(node, include_sub_keys=True)
        trace_keys = check_type(trace_keys, list[DataTraceKey])
        pipeline_nodes = list()
        alias_timestamp = None
        for trace_key in trace_keys:
            trace = self._state.data_tracer.get_trace_with_key(trace_key)
            timestamp = get_statement_timestamp(node)
            last_prop_node = trace.get_properties_at(node, timestamp)
            if last_prop_node is None and len(trace_key) > 1:
                # This means that there's no trace for this object yet. This is possible when dealing
                # with the key of a sub-object like a subscript or an attribute call (which is
                # identifiable by the length of the key). We'll just ignore these cases, as we can fall
                # back on the super-object's properties.
                continue
            last_prop_node = check_type(last_prop_node, (nodes.AssignName, nodes.Subscript))
            if alias_timestamp is not None and get_statement_timestamp(last_prop_node) < alias_timestamp:
                # This sub-object assignment precedes a name to name assignment of the name itself (e.g.,
                # `x[["a"]] = ...` before `x = x` or `y, x = z, x`), so it is part of the source name's pipeline
                # already (#115).
                continue
            source_node = self._state.data_tracer.resolve_to_assigned_value_node(last_prop_node, follow_names=False)
            source_node = check_type(source_node, nodes.NodeNG)
            # Unpacking a name is not an alias of the whole object. Follow scalar aliases to a known
            # sequence or call, then extract the selected element or keep this target as the call's output.
            node_idx = None
            target_sequence = last_prop_node.parent
            if isinstance(target_sequence, nodes.Tuple | nodes.List):
                node_idx = target_sequence.elts.index(last_prop_node)
                if isinstance(source_node, nodes.Name) and not any(
                    isinstance(element, nodes.Starred) for element in target_sequence.elts
                ):
                    resolved_source = self._resolve_unpack_value(source_node)
                    if isinstance(resolved_source, nodes.Call):
                        source_node = resolved_source
                    elif (
                        isinstance(resolved_source, nodes.Tuple | nodes.List)
                        and len(resolved_source.elts) == len(target_sequence.elts)
                        and not any(isinstance(element, nodes.Starred) for element in resolved_source.elts)
                    ):
                        source_node = resolved_source

            if isinstance(source_node, AstroidName):
                # This is a name to name assignment (e.g., `x = y` or `x = x`); these are not relevant to visualize
                # or extract. The assigned name holds the same data as the source name, so we use its pipeline,
                # which includes the source name's sub-object (e.g., column) assignments.
                source_pipeline = self.extract_for(source_node)
                pipeline_nodes.append(source_pipeline)
                # NOTE: This relies on `get_key` listing the name's own key before the keys of its sub-objects.
                alias_timestamp = get_statement_timestamp(last_prop_node)
                continue

            parents = self.extract_for(source_node, node_idx=node_idx)
            if isinstance(parents, PipelineNode):
                if isinstance(parents.ast_node, AstroidName):
                    # This is a name to name assignment in a tuple (e.g., `x, y = a, b`); these are not relevant to
                    # visualize or extract either. Like above, the source name's pipeline includes its sub-object
                    # assignments.
                    pipeline_nodes.append(parents)
                    alias_timestamp = get_statement_timestamp(last_prop_node)
                    continue
                parents = [parents]
            new_node = PipelineNode(ast_node=last_prop_node, is_root_node=False, parents=parents, children=None)
            pipeline_nodes.append(new_node)

        if len(pipeline_nodes) == 1:
            # If there's only one, there's no need to add a virtual node.
            pipeline = pipeline_nodes[0]
        else:
            # NOTE: This is not a node that's literally implemented in the pipeline; this one indicates uncertainty of
            # where the data can come from.
            pipeline = PipelineNode(ast_node=node, is_root_node=False, parents=pipeline_nodes, children=None)
        return pipeline

    def _resolve_unpack_value(self, node: nodes.Name) -> nodes.NodeNG | None:
        """Follow scalar assignments at each alias's own position, not at the use of the final target."""
        tracer = self._state.data_tracer
        value: nodes.NodeNG | None = node
        while isinstance(value, nodes.Name):
            keys = check_type(tracer.get_key(value, include_sub_keys=True), list[DataTraceKey])
            if len(keys) != 1 or not tracer.trace_exists(keys[0]):
                return None  # A missing or separately written sub-object can't be selected from the original value.
            trace = tracer.get_trace_with_key(keys[0])
            assignment = trace.get_properties_at(value, get_statement_timestamp(value))
            if not isinstance(assignment, nodes.AssignName) or not isinstance(
                assignment.parent, nodes.Assign | nodes.AnnAssign
            ):
                return None  # Do not follow values already unpacked from a different sequence.
            value = tracer.resolve_to_assigned_value_node(assignment, follow_names=False)

        return value

    def _extract_trace_for_tuple(self, node: nodes.Tuple, node_idx: int | None = None, **kwargs) -> PipelineNode:
        pl = self._extract_trace_for_list(node, node_idx)
        return pl

    def _extract_trace_for_list(self, node: nodes.List | nodes.Tuple, node_idx: int | None = None, **kwargs) -> PipelineNode:
        if all(isinstance(ele, nodes.Const) for ele in node.elts):
            pl = PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)
            return pl
        else:
            if node_idx is None:
                # The sequence is used as a whole (e.g., `pandas.concat(_dil_cae_0)` after preprocessing hoisted
                # `[a, b]` into `_dil_cae_0`), so its data comes from all of its elements.
                element_pipelines = [self.extract_for(element) for element in node.elts]
                pl = PipelineNode(ast_node=node, is_root_node=False, parents=element_pipelines, children=None)
                return pl
            parent = node.elts[node_idx]
            if not isinstance(parent, nodes.NodeNG):
                raise TypeError(f"Expected nodes.NodeNG for parent, received {type(parent)}")
            pl = self._extract_for(parent)
            return pl

    def _extract_trace_for_dict(self, node: nodes.Dict, **kwargs) -> PipelineNode:
        if all(isinstance(key, nodes.Const) and isinstance(value, nodes.Const) for key, value in node.items):
            return PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)
        else:
            return BrokenPipelineNode(reason="Unsupported (non-constant dict)")

    def _extract_trace_for_call(self, node: nodes.Call, **kwargs) -> PipelineCallNode | BrokenPipelineNode:
        kwargs_: EnrichedKwargs = self._state.node_kwarg_resolver.get(node, set_defaults=False)
        parents: List[PipelineNode] = list()
        kw_to_parent = dict()
        for keyword in kwargs_.keywords():
            args = kwargs_.get(keyword=keyword)
            if isinstance(args, nodes.NodeNG):
                args_ = [args]
            else:
                args_ = args
            args_ = (arg for arg in args_ if isinstance(arg, AstroidName))
            arg_pls = list()
            for sub_arg in args_:
                sub_pipeline = self.extract_for(sub_arg)
                parents.append(sub_pipeline)
                arg_pls.append(sub_pipeline)
            if isinstance(args, nodes.NodeNG) and len(arg_pls) > 0:
                kw_to_parent[keyword] = arg_pls[0]
            else:
                kw_to_parent[keyword] = arg_pls

        # NOTE: There's no reason for a try-catch here; if we managed to
        # extract the enriched kwargs, we can get the name here too.
        imported_name = self._state.call_name_resolver.resolve(node)
        pl = PipelineCallNode(
            ast_node=node,
            is_root_node=False,
            parents=parents,
            children=None,
            kwargs=kwargs_,
            keyword_to_parent_mapping=kw_to_parent,
            imported_name=imported_name,
        )
        return pl

    def _extract_trace_for_subscript(self, node: nodes.Subscript, **kwargs) -> PipelineNode:
        sub_pipeline_of_name = self.extract_for(node.value)
        parents = [sub_pipeline_of_name]
        kw_to_parent = {
            "self": sub_pipeline_of_name,
        }
        if isinstance(node.slice, AstroidName):
            sub_pipeline_of_slice = self.extract_for(node.slice)
            parents.append(sub_pipeline_of_slice)
            kw_to_parent["slice"] = sub_pipeline_of_slice
        kwargs = self._state.node_kwarg_resolver.get(node)
        pl = PipelineCallNode(
            ast_node=node,
            is_root_node=False,
            parents=parents,
            children=None,
            kwargs=kwargs,
            keyword_to_parent_mapping=kw_to_parent,
        )
        return pl

    def _extract_trace_for_attribute(self, node: nodes.Attribute, **kwargs) -> PipelineNode:
        expression = node.expr
        if isinstance(expression, AstroidName) and not self._state.data_tracer.trace_exists(expression):
            # Names without a trace aren't data (e.g., the module in `numpy.nan`), so the attribute is a root.
            pl = PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)
            return pl
        # The attribute is read from the data of its expression (e.g., `X.iloc` or `X.values`).
        expression_pipeline = self.extract_for(expression)
        pl = PipelineNode(ast_node=node, is_root_node=False, parents=[expression_pipeline], children=None)
        return pl

    def _extract_trace_for_const(self, node: nodes.Const, **kwargs) -> PipelineNode:
        pl = PipelineNode(ast_node=node, is_root_node=True, parents=list(), children=None)
        return pl


@cache
def build_pipeline_trace(node: nodes.NodeNG, state: CheckerState, raise_on_exception: bool = True) -> PipelineNode:
    """
    Helper method to build a pipeline trace without
    instantiating a PipelineExtracter instance yourself.
    This method is cached.
    """
    extracter = PipelineExtracter(state=state, raise_on_exception=raise_on_exception)
    pipeline = extracter.extract_for(node=node)
    return pipeline
