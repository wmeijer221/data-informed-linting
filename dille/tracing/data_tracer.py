import logging
from collections.abc import Mapping
from functools import cache
from typing import Dict, Optional, Tuple

import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.types import AstroidName
from dille.astroid.name import format_as_subscript, resolve_named_object
from dille.astroid.node_timestamp import get_timestamp_from
from dille.astroid.node_to_string import node_to_string
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.properties.property_container import PropertyContainer
from dille.util.depricated import dille_deprecated

logger = logging.getLogger(__name__)


class DataTrace:
    def __init__(self, node: nodes.NodeNG):
        self._node = node
        self._trace = dict()

    def add_timestamp(self, node: nodes.NodeNG):
        timestamp = get_timestamp_from(node)
        if timestamp in self._trace:
            # TODO: This breaks when assigning to a tuple.
            raise ValueError(f"Duplicate timestamp {timestamp}.")
        self._trace[timestamp] = PropertyContainer(node)

    def get_properties_at(self, node: nodes.NodeNG, timestamp: Optional[int] = None) -> PropertyContainer | None:
        properties = self._get_properties_at(node, timestamp)
        if properties is None:
            # Logging this to be able to see how prevalent it is; and whether
            # we should just throw an error instead blaming the AST preprocessing.
            logger.warning(f"Could not find properties for node: {node_to_string(node)}")
        return properties

    def _get_properties_at(self, node: nodes.NodeNG, timestamp: Optional[int] = None) -> PropertyContainer | None:
        if isinstance(node, nodes.AssignName):
            e = 1
        else:
            e = 0
        if timestamp is None:
            timestamp = get_timestamp_from(node)
        last_t = None
        for t in self._trace.keys():
            # NOTE: This assumption (>) is highly dependent on the granularity of time.
            if (t - e) >= timestamp:
                break
            last_t = t
        if last_t is None:
            return None
        trace = self._trace[last_t]
        return trace

    def get_node_at(self, node: nodes.NodeNG, timestamp: Optional[int] = None) -> nodes.NodeNG | None:
        props = self.get_properties_at(node, timestamp=timestamp)
        if props is None:
            return None
        prop_node = props._node
        return prop_node

    def get_node(self) -> nodes.NodeNG:
        return self._node


class DataTracer:
    def __init__(self):
        self._data: Dict[Tuple, DataTrace] = dict()
        self._add_trace_for = AstroidCommandHelper(invoker=self, command_prefix="_add_trace_for_")
        self._get_trace_of = AstroidCommandHelper(invoker=self, command_prefix="_get_trace_of_")

    def add_trace_from_key(self, key: str | Tuple[str, ...], node: nodes.NodeNG, overwrite: bool = False) -> DataTrace:
        if isinstance(key, str):
            key = (key,)
        if key in self._data and not overwrite:
            trace = self._get_trace_with_key(key)
            return trace
        trace = DataTrace(node)
        self._data[key] = trace
        return trace

    def _add_trace_for_name(self, name_node: AstroidName):
        # NOTE: We assume there's only one. i.e., we ignore `del` clauses for now.
        _name = name_node.name
        if _name in self._data:
            raise ValueError(f"Duplicate assignname {name_node}")
        trace = self.add_trace_from_key(_name, name_node)
        self._add_properties_at(name_node)
        return trace

    def _add_trace_for_assignname(self, assign_name_node: nodes.AssignName) -> DataTrace:
        trace = self._add_trace_for_name(assign_name_node)
        return trace

    def _add_trace_for_subscript(self, subscript_node: nodes.Subscript) -> DataTrace:
        key = resolve_named_object(subscript_node)
        trace = self.add_trace_from_key(key, subscript_node)
        self._add_properties_at(subscript_node)
        return trace

    def _add_trace_for_tuple(self, tuple: nodes.Tuple):
        traces = list()
        for ele in tuple.elts:
            res = self._add_trace_for(ele)
            traces.append(res)
        return traces

    def add_trace(self, target_node: AstroidName | nodes.Subscript | nodes.Tuple) -> DataTrace | None:
        trace = self._add_trace_for(target_node)
        return trace

    def _get_trace_with_key(self, key: Tuple[str, ...]) -> DataTrace:
        if key not in self._data:
            raise KeyError(f"Unknown trace key, {key}")
        trace = self._data[key]
        return trace

    def _get_trace_of_name(self, name: AstroidName) -> DataTrace:
        name_ = name.name
        key = (name_,)
        trace = self._get_trace_with_key(key)
        return trace

    def _get_trace_of_assignname(self, assign_name: nodes.AssignName) -> DataTrace:
        trace = self._get_trace_of_name(assign_name)
        return trace

    def _get_trace_of_attribute(self, attribute: nodes.Attribute) -> DataTrace:
        raise DilleNotImplementedError()

    def _get_trace_of_subscript(self, subscript: nodes.Subscript) -> DataTrace | Mapping[Tuple[str], DataTrace]:
        # Figures out what slice to use.
        if isinstance(subscript.slice, nodes.Name):
            slice_ = self.resolve_to_assigned_value_node(subscript.slice)
        else:
            slice_ = subscript.slice

        # Finds the trace for the slice.
        if not isinstance(slice_, (nodes.Const, nodes.List)):
            raise DilleNotImplementedError(f"Expected Const or List[Const], received {type(slice_)}")

        # Gets traces of each column.
        base_key = resolve_named_object(subscript.value)
        all_traces = dict()
        if isinstance(slice_, nodes.Const):
            key_suffix = format_as_subscript(slice_.value)
            key = (*base_key, key_suffix)
            trace = self.get_trace_from_key(key)
            all_traces[key] = trace
        elif isinstance(slice_, nodes.List):
            if any(not isinstance(ele, nodes.Const) for ele in slice_.elts):
                raise DilleException(f"Expected List[Const], received {type(slice_)}")
            keys = ((*base_key, format_as_subscript(ele.value)) for ele in slice_.elts)
            for key in keys:
                all_traces[key] = self.get_trace_from_key(key)

        # Fallback behaviour
        has_missing = any(value is None for value in all_traces.values())
        if has_missing:
            base_trace = self.get_trace_from_key(base_key)
        for key, value in all_traces.items():
            if value is None:
                all_traces[key] = base_trace

        # HACK: Workaround for the TODO I wrote at the top.
        if isinstance(slice_, nodes.Const):
            key_suffix = format_as_subscript(slice_.value)
            key = (*base_key, key_suffix)
            trace = all_traces[key]
            return trace

        # TODO: This method really should only return DataTrace objects;
        # it currently violates the interface contract. if we reach this
        # point, we're returning a dict...
        logger.debug(
            f"Returning trace from subscript as a dict; this should not happen, yet it does : {node_to_string(subscript)}"
        )
        return all_traces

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
            assert isinstance(assigned_node, nodes.AssignName | nodes.Tuple)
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

    @cache
    def _resolve_name(self, name_node: AstroidName) -> nodes.Assign | nodes.AnnAssign:
        """Helper method that resolves a name to its last assignment."""
        if isinstance(name_node, nodes.Name):
            trace = self.get_trace_as_datatrace(name_node)
            props = trace.get_properties_at(name_node)
            assert isinstance(props, PropertyContainer), type(props)
            source_node = props.get_node()
        else:
            # We don't need to resolve AssignName objects, as these are the assigned thing itself.
            source_node = name_node
        if isinstance(source_node.parent, nodes.Tuple):
            source_node = source_node.parent
        if not isinstance(source_node.parent, nodes.Assign | nodes.AnnAssign):
            raise DilleNotImplementedError(f"Expected [`Assign`, `AnnAssign`], not {type(source_node.parent)}")
        return source_node.parent

    @dille_deprecated("Use `get_trace_as_datatrace` instead.")
    def get_trace(self, node: nodes.NodeNG) -> DataTrace | Mapping[Tuple[str], DataTrace] | None:
        trace = self._get_trace_of.invoke_command(node)
        return trace

    def get_trace_as_datatrace(self, node: nodes.NodeNG) -> DataTrace:
        # TODO: This becomes obsolete once we no longer return dicts as datatraces.
        trace = self._get_trace_of.invoke_command(node)
        if not isinstance(trace, DataTrace):
            raise DilleNotImplementedError("Retrieved trace that was not of type `DataTrace`. This is not supported.")
        return trace

    def get_trace_from_key(self, key: str | Tuple[str]) -> DataTrace | None:
        if isinstance(key, str):
            key = (key,)
        if key not in self._data:
            return None
        trace = self._data[key]
        return trace

    def _add_properties_at(self, node: nodes.NodeNG):
        trace: DataTrace = self._get_trace_of.invoke_command(node)
        trace.add_timestamp(node)
