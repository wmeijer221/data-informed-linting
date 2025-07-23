from collections.abc import Sequence
import logging
from typing import Optional

import astroid

from dille.util.astroid.name import _resolve_named_object, get_timestamp_from
from dille.util.astroid.call_interface import (
    is_constructor_call,
    get_function_id_from_call,
    extract_call_arguments_from_node,
    Kwargs
)
from dille.util.astroid.stringify import stringify
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper
from dille.util.safe_dict import SafeDict

logger = logging.getLogger(__name__)


class NoSuchCallException(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class CallTracer:
    def __init__(self):
        self._call_trace = SafeDict(default_value=list)
        self._add_trace = AstroidCommandHelper(
            self, command_prefix="_add_trace_for_")

    def _add_trace_for_call(self, call_node: astroid.Call):
        try:
            source_node = get_function_id_from_call(
                call_node, search_globals=False, cache_result=False)
        except ValueError as e:
            logger.error(f"Failed tracing call {stringify(call_node)}: {e}")
        obj_name = source_node.split(".")
        key = (*obj_name[:-1],)
        self._call_trace[key].append(call_node)

    def _add_trace_for_assign(self, assign_node: astroid.Assign):
        call_node = assign_node.value
        if not isinstance(call_node, astroid.Call):
            return
        for target in assign_node.targets:

            if isinstance(target, astroid.Tuple):
                real_targets = target.elts
            else:
                real_targets = [target]

            for targ in real_targets:
                key = _resolve_named_object(targ)
                self._call_trace[key].append(call_node)

    def _add_trace_for_annassign(self, ann_assign_node: astroid.AnnAssign):
        self._add_trace_for_assign(ann_assign_node)

    def add_trace(self, node: astroid.Call | astroid.Assign | astroid.AnnAssign):
        success, _ = self._add_trace.safe_call(node)
        if not success:
            logger.warning(f"Could not add trace for {stringify(node)}")

    def get_trace(self, call_node: astroid.Call) -> Sequence[astroid.NodeNG]:
        source_node = get_function_id_from_call(
            call_node, search_globals=False, cache_result=False)
        obj_name = source_node.split(".")
        key = (*obj_name[:-1],)
        trace = self._call_trace[key]
        return trace

    def get_constructor_of(self, call_node: astroid.Call) -> Optional[astroid.NodeNG]:
        if is_constructor_call(call_node):
            return call_node
        trace = self.get_trace(call_node)
        last_constr = None
        final_t = get_timestamp_from(call_node)
        last_constr = None
        for ele in trace:
            ele_t = get_timestamp_from(ele)
            if ele_t >= final_t:
                break
            if is_constructor_call(ele):
                last_constr = ele
        return last_constr

    def get_constructor_kwargs_of(
            self,
            call_node: astroid.Call
    ) -> Optional[Kwargs]:
        """
        Helper method that calls `get_constructor_of`
        and immediately extracts its kwargs.
        """
        constructor = self.get_constructor_of(call_node)
        if constructor is None:
            return None
        kwargs = extract_call_arguments_from_node(constructor)
        return kwargs

    def get_last_call_of_type(
            self,
            call_node: astroid.Call,
            method_name: str | Sequence[str]
    ) -> Optional[astroid.NodeNG]:
        if isinstance(method_name, str):
            method_name = set((method_name,))
        else:
            method_name = set(method_name)
        trace = self.get_trace(call_node)
        final_t = get_timestamp_from(call_node)
        last_constr = None
        for ele in trace:
            ele_t = get_timestamp_from(ele)
            if ele_t >= final_t:
                break
            if not isinstance(ele, astroid.Call):
                continue
            func_name = get_function_id_from_call(ele)
            if func_name in method_name:
                last_constr = ele
        if last_constr is None:
            raise NoSuchCallException(
                f'There is no "last call" of type "{method_name}"')
        return last_constr

    def get_last_call_kwargs_of_type(
            self,
            call_node: astroid.Call,
            method_name: str | Sequence[str]
    ) -> Optional[Kwargs]:
        """
        Helper method that calls `get_last_call_of_type`
        and immediately extracts its kwargs.
        """
        constructor = self.get_last_call_of_type(call_node, method_name)
        if constructor is None:
            return None
        kwargs = extract_call_arguments_from_node(constructor)
        return kwargs
