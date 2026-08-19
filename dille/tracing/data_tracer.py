import logging
from dataclasses import dataclass
from functools import cache
from typing import Tuple, TypeAlias

import astroid.nodes as nodes
from astroid.const import Context

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.tracing.data_trace import DataTrace

logger = logging.getLogger(__name__)

_SUBSCRIPT_NAME_FORMAT = "[{}]"


DataTraceKey: TypeAlias = Tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class _DataTraceKey:
    """
    Data object containing the generated key,
    and the node on which it was based.
    """

    key: Tuple[str, ...]
    node: nodes.NodeNG

    def __hash__(self) -> int:
        return hash(self.key)


class DataTracer:
    """Data container for storing named objects: names, dicts, etc."""

    def __init__(self):
        self._data: dict[DataTraceKey, DataTrace] = dict()
        self._key_resolver = _DataTracerKeyResolver(data_tracer=self)

    def get_singular_key(self, node: nodes.NodeNG) -> DataTraceKey:
        trace_key = self.get_key(node)
        if isinstance(trace_key, list):
            assert len(trace_key) == 1, len(trace_key)
            return trace_key[0]
        else:
            return trace_key

    def get_key(self, node: nodes.NodeNG) -> DataTraceKey | list[DataTraceKey]:
        trace_keys = self._get_key(node)
        trace_keys = self._parse_key_to_public_interface(trace_keys)
        return trace_keys

    def add_trace(self, node: nodes.NodeNG) -> DataTraceKey | list[DataTraceKey]:
        # We assert this because the node needs to be assignable (we require it
        # to be on the left-hand side of an assignment; i.e., `x = ...`).
        assert isinstance(node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript | nodes.Tuple | nodes.List), type(node)
        assert not isinstance(node, nodes.Tuple) or node.ctx == Context.Store, node.ctx
        assert not isinstance(node, nodes.Subscript) or node.ctx == Context.Store, node.ctx
        assert not isinstance(node, nodes.List) or node.ctx == Context.Store, node.ctx

        trace_keys = self._get_key(node)
        if isinstance(trace_keys, list):
            for ele in trace_keys:
                assert isinstance(ele.node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript), type(ele.node)
                assert not isinstance(ele.node, nodes.Subscript) or ele.node.ctx == Context.Store, ele.node.ctx
                self._add_trace_with_key(ele, ele.node)
        else:
            assert isinstance(trace_keys.node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript), type(trace_keys.node)
            assert not isinstance(trace_keys.node, nodes.Subscript) or trace_keys.node.ctx == Context.Store, trace_keys.node.ctx
            self._add_trace_with_key(trace_keys, trace_keys.node)
        trace_keys = self._parse_key_to_public_interface(trace_keys)
        return trace_keys

    def _get_key(self, node: nodes.NodeNG) -> _DataTraceKey | list[_DataTraceKey]:
        trace_keys = self._key_resolver.build_key_from(node)
        return trace_keys

    def _parse_key_to_public_interface(
        self, trace_keys: _DataTraceKey | list[_DataTraceKey]
    ) -> DataTraceKey | list[DataTraceKey]:
        if isinstance(trace_keys, list):
            trace_keys_ = [ele.key for ele in trace_keys]
        else:
            trace_keys_ = trace_keys.key
        return trace_keys_

    def add_trace_with_other_canonical_name(
        self, key_node: nodes.NodeNG, other_node: nodes.NodeNG
    ) -> DataTraceKey | list[DataTraceKey]:
        # HACK: This method is unintuitive, as we're now storing a value as if it's some other value.
        # Please don't use this, future me. It's more or less exclusively here to support subscripts of
        # which the slice is not explicitly assigned in the code.

        # We need to verify whether the assigned name is on the left-hand side of the assignment.
        assert isinstance(other_node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript), type(other_node)
        assert not isinstance(other_node, nodes.Subscript) or other_node.ctx == Context.Store, other_node.ctx

        trace_key = self._get_key(key_node)
        if isinstance(trace_key, list):
            for ele in trace_key:
                self._add_trace_with_key(ele, other_node)
        else:
            self._add_trace_with_key(trace_key, other_node)
        trace_key = self._parse_key_to_public_interface(trace_key)
        return trace_key

    def get_trace(self, node: nodes.NodeNG) -> DataTrace | list[DataTrace]:
        trace_key = self.get_key(node)
        if isinstance(trace_key, list):
            all_traces = list()
            for ele in trace_key:
                trace = self.get_trace_with_key(ele)
                all_traces.append(trace)
            return all_traces
        else:
            trace = self.get_trace_with_key(trace_key)
            return trace

    def get_singular_trace(self, node: nodes.NodeNG) -> DataTrace:
        """
        Helper method that can be used when you're sure you
        won't retrieve a dictionary as a DataTrace.
        """
        trace = self.get_trace(node)
        if isinstance(trace, DataTrace):
            return trace
        else:
            assert len(trace) == 1, len(trace)
            trace = trace[0]
            return trace

    def resolve_to_assigned_value_node(self, name: AstroidName) -> nodes.NodeNG | None:
        """
        Retrieves the assigned value of the passed name node.
        If this node was previously assigned to by a name, it
        recursively continues resolving for that name until a
        non-name value is reached. This value node is then
        returned.
        """
        assign = self._resolve_name(name)
        value = assign.value
        if isinstance(value, AstroidName):
            # Recursively resolves the name until an actual value is reached.
            value = self.resolve_to_assigned_value_node(value)
        return value

    def resolve_to_canonical_name_node(self, name_node: AstroidName) -> nodes.AssignName:
        """
        Retrieves the `AssignName` node that, representing the same
        object as the passed name node, in the position where it was
        most recently assigned to with a non-Name value. This method
        is very similar to `resolve_to_assigned_value_node`, but
        returns the assigned name rather than the assigned value.
        """

        def __find_name_in_assigned_targets(assigned_node: nodes.NodeNG) -> nodes.AssignName:
            assert isinstance(assigned_node, nodes.AssignName | nodes.Tuple), type(assigned_node)
            if isinstance(assigned_node, nodes.AssignName) and name_node.name == assigned_node.name:
                return assigned_node
            elif isinstance(assigned_node, nodes.Tuple):
                for ele in assigned_node.elts:
                    assert isinstance(ele, nodes.AssignName), type(ele)
                    if name_node.name == ele.name:
                        return ele
            raise DilleException(f"Could not find assigned target name {name_node}")

        assign = self._resolve_name(name_node)
        if isinstance(assign.value, nodes.Name):
            # Recursively resolves the name until the root value is found.
            root_name = self.resolve_to_canonical_name_node(assign.value)
            return root_name

        if isinstance(assign, nodes.AnnAssign):
            root_name = __find_name_in_assigned_targets(assign.target)
            return root_name

        # Searches for it in a nodes.Assign object.
        root_name = None
        for assign_name in assign.targets:
            root_name = __find_name_in_assigned_targets(assign_name)
            if root_name is not None:
                return root_name

        raise DilleException(f"Could not find assigned target name {name_node}")

    def _add_trace_with_key(self, key: _DataTraceKey, node: nodes.NodeNG):
        if not self.trace_exists(key.key):
            new_trace = DataTrace(key.key, node)
            self._data[key.key] = new_trace
        self._data[key.key].add_timestamp(node)

    def get_trace_with_key(self, key: DataTraceKey) -> DataTrace:
        assert self.trace_exists(key), key
        trace = self._data[key]
        return trace

    def trace_exists(self, key: DataTraceKey) -> bool:
        exists = key in self._data
        return exists

    @cache
    def _resolve_name(self, name_node: AstroidName) -> nodes.Assign | nodes.AnnAssign:
        """Helper method that resolves a name to its last assignment."""
        if isinstance(name_node, nodes.AssignName):
            # Assign names don't need resolving.
            source_node = name_node
        else:
            # We resolve the name.
            trace = self.get_trace(name_node)
            assert isinstance(trace, DataTrace), type(trace)
            source_node = trace.get_properties_at(name_node)
            assert isinstance(source_node, nodes.NodeNG), type(source_node)
        if isinstance(source_node.parent, nodes.Tuple):
            source_node = source_node.parent
        if not isinstance(source_node.parent, nodes.Assign | nodes.AnnAssign):
            raise DilleNotImplementedError(f"Expected [`Assign`, `AnnAssign`], not {type(source_node.parent)}")
        return source_node.parent

    def _add_properties_at(self, node: nodes.NodeNG):
        trace = self.get_trace(node)
        assert isinstance(trace, DataTrace), type(trace)
        trace.add_timestamp(node)


class _DataTracerKeyResolver(AstroidCommandHelper[_DataTraceKey | list[_DataTraceKey]]):
    """Helper class that resolves astroid objects to data trace keys."""

    def __init__(self, data_tracer: DataTracer):
        self._data_tracer = data_tracer
        super().__init__(command_prefix="_build_key_from_")

    def build_key_from(self, node: nodes.NodeNG) -> _DataTraceKey | list[_DataTraceKey]:
        trace_key = self.invoke_command(node)
        return trace_key

    def _build_key_from_name(self, node: AstroidName) -> _DataTraceKey:
        key = _DataTraceKey(key=(node.name,), node=node)
        return key

    def _build_key_from_assignname(self, node: nodes.AssignName) -> _DataTraceKey:
        key = self._build_key_from_name(node)
        return key

    def _build_key_from_subscript(self, node: nodes.Subscript) -> list[_DataTraceKey]:
        all_keys = list()
        root_key = self.build_key_from(node.value)
        if isinstance(root_key, list):
            for ele in root_key:
                trace_key = self.__get_key_from_slice_element(ele, node, node.slice)
                if isinstance(trace_key, list):
                    all_keys.extend(trace_key)
                else:
                    all_keys.append(trace_key)
        else:
            trace_key = self.__get_key_from_slice_element(root_key, node, node.slice)
            if isinstance(trace_key, list):
                all_keys.extend(trace_key)
            else:
                all_keys.append(trace_key)
        return all_keys

    def __get_key_from_slice_element(
        self, root_key: _DataTraceKey, parent_node: nodes.NodeNG, slice_node: nodes.NodeNG
    ) -> _DataTraceKey | list[_DataTraceKey]:
        """Helper method that resolves the keys of subscript slices."""
        if isinstance(slice_node, nodes.Const):
            key_suffix = format_as_subscript(slice_node.value)
            trace_key = (*root_key.key, key_suffix)
            trace_key = _DataTraceKey(key=trace_key, node=parent_node)
            return trace_key
        elif isinstance(slice_node, nodes.Name):
            slice_node_value = self._data_tracer.resolve_to_assigned_value_node(slice_node)
            assert not isinstance(slice_node_value, AstroidName | None), type(slice_node_value)
            trace_key = self.__get_key_from_slice_element(root_key, parent_node, slice_node_value)
            return trace_key
        elif isinstance(slice_node, nodes.List):
            all_keys = list()
            for ele in slice_node.elts:
                assert isinstance(ele, nodes.NodeNG), type(ele)
                trace_key = self.__get_key_from_slice_element(root_key, parent_node, ele)
                if isinstance(trace_key, list):
                    all_keys.extend(trace_key)
                else:
                    all_keys.append(trace_key)
            return all_keys
        else:
            raise DilleNotImplementedError(f"`__get_key_from_slice_element` with {type(slice_node)=}.")

    def _build_key_from_tuple(self, node: nodes.Tuple | nodes.List) -> list[_DataTraceKey]:
        all_keys = list()
        for ele in node.elts:
            assert isinstance(ele, nodes.NodeNG), type(ele)
            ele_key = self.build_key_from(ele)
            all_keys.append(ele_key)
        return all_keys

    def _build_key_from_list(self, node: nodes.List) -> list[_DataTraceKey]:
        all_keys = self._build_key_from_tuple(node)
        return all_keys


def format_as_subscript(key: str) -> str:
    """Helper method to format strings as if it's a substring."""
    substring_key = _SUBSCRIPT_NAME_FORMAT.format(key)
    return substring_key
