from collections.abc import Mapping
import logging
from typing import Tuple

import astroid

from dille.util.astroid.name import get_timestamp_from, _resolve_named_object, SUBSCRIPT_NAME_FORMAT
from dille.util.astroid.stringify import stringify
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.properties.property_container import PropertyContainer

logger = logging.getLogger(__name__)


class DataTrace:
    def __init__(self, node: astroid.NodeNG):
        self._node = node
        self._trace = dict()

    def add_timestamp(self, node: astroid.NodeNG):
        timestamp = get_timestamp_from(node)
        if timestamp in self._trace:
            raise ValueError(f"Duplicate timestamp {timestamp}.")
        self._trace[timestamp] = PropertyContainer(node)

    def get_properties_at(self, node: astroid.NodeNG) -> PropertyContainer:
        if isinstance(node, astroid.AssignName):
            e = 1
        else:
            e = 0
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


class DataTracer:
    def __init__(self):
        self._data = dict()
        self._add_trace = AstroidCommandHelper(
            self, command_prefix="_add_trace_for_")
        self._get_trace = AstroidCommandHelper(
            self, command_prefix="_get_trace_of_")

    def add_trace_from_key(self, key: str | Tuple[str], node: astroid.NodeNG, overwrite: bool = False) -> DataTrace:
        if isinstance(key, str):
            key = (key,)
        if key in self._data and not overwrite:
            return self._data[key]
        trace = DataTrace(node)
        self._data[key] = trace
        return trace

    def _add_trace_for_name(self, name_node: astroid.Name):
        # NOTE: We assume there's only one. i.e., we ignore `del` clauses for now.
        _name = name_node.name
        if _name in self._data:
            raise ValueError(f"Duplicate assignname {name_node}")
        trace = self.add_trace_from_key(_name, name_node)
        self._add_properties_at(name_node)
        return trace

    def _add_trace_for_assignname(self, assign_name_node: astroid.AssignName) -> DataTrace:
        trace = self._add_trace_for_name(assign_name_node)
        return trace

    def _add_trace_for_subscript(self, subscript_node: astroid.Subscript) -> DataTrace:
        key = _resolve_named_object(subscript_node)
        trace = self.add_trace_from_key(key, subscript_node)
        self._add_properties_at(subscript_node)
        return trace

    def _add_trace_for_tuple(self, tuple: astroid.Tuple):
        traces = list()
        for ele in tuple.elts:
            res = self._add_trace.call(ele)
            traces.append(res)
        return traces

    def add_trace(
        self, target_node: astroid.Name | astroid.AssignName | astroid.Subscript | astroid.Tuple
    ) -> DataTrace | None:
        success, trace = self._add_trace.safe_call(target_node)
        if not success:
            logger.warning(f"Could not add data for node {stringify(target_node)}")
        return trace

    def _get_trace_of_name(self, name: astroid.Name) -> DataTrace:
        name = name.name
        key = (name,)
        trace = self._data[key]
        return trace

    def _get_trace_of_assignname(self, assign_name: astroid.AssignName):
        trace = self._get_trace_of_name(assign_name)
        return trace

    def _get_trace_of_subscript(self, subscript: astroid.Subscript) -> DataTrace | Mapping[Tuple[str], DataTrace]:
        if isinstance(subscript.slice, astroid.Const):
            key = _resolve_named_object(subscript)
            trace = self._data[key]
        elif isinstance(subscript.slice, astroid.List):
            assert all(isinstance(ele, astroid.Const)
                       for ele in subscript.slice.elts)
            base_key = _resolve_named_object(subscript.value)
            keys = ((*base_key, SUBSCRIPT_NAME_FORMAT.format(ele.value))
                    for ele in subscript.slice.elts)
            trace = {key: self._data[key] for key in keys}
        else:
            raise DilleNotImplementedError(
                f'Getting subscript trace with slice {stringify(subscript.slice)}')
        return trace

    def get_trace(self, node: astroid.NodeNG) -> DataTrace | Mapping[Tuple[str], DataTrace] | None:
        success, trace = self._get_trace.safe_call(node)
        if not success:
            logger.warning(f"Could not add data for node {stringify(node)}")
        return trace

    def get_trace_from_key(self, key: str | Tuple[str]) -> DataTrace | None:
        if isinstance(key, str):
            key = (key,)
        if key not in self._data:
            return None
        trace = self._data[key]
        return trace

    def _add_properties_at(self, node: astroid.NodeNG):
        trace: DataTrace = self._get_trace.call(node)
        trace.add_timestamp(node)
