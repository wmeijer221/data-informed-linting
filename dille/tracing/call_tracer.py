from collections.abc import Sequence
import logging
from typing import Optional

import astroid

from dille.astroid.type_inference import AstroidImportNameResolver
from dille.astroid.name import resolve_named_object
from dille.astroid.node_timestamp import get_timestamp_from
from dille.tracing.data_tracer import DataTracer
from dille.tracing.enriched_kwargs import extract_call_arguments_from_call, EnrichedKwargs
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper
from dille.util.exceptions.dille_exception import DilleException
from dille.util.safe_dict import SafeDict

logger = logging.getLogger(__name__)


class NoSuchCallException(DilleException):
    pass


class CallTracer:
    def __init__(self, data_tracer: DataTracer):
        self._data_tracer = data_tracer
        self._call_trace = SafeDict(default_value=list)
        self._add_trace = AstroidCommandHelper(
            self, command_prefix="_add_trace_for_")
        self._name_resolver = AstroidImportNameResolver(self._data_tracer)

    def _add_trace_for_call(self, call_node: astroid.Call):
        obj_name = _get_name_from_call(call_node)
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
                key = resolve_named_object(targ)
                self._call_trace[key].append(call_node)

    def _add_trace_for_annassign(self, ann_assign_node: astroid.AnnAssign):
        self._add_trace_for_assign(ann_assign_node)

    def add_trace(self, node: astroid.Call | astroid.Assign | astroid.AnnAssign):
        trace = self._add_trace.call(node)
        return trace

    def get_trace(self, call_node: astroid.Call) -> Sequence[astroid.NodeNG]:
        obj_name = _get_name_from_call(call_node)
        key = (*obj_name[:-1],)
        trace = self._call_trace[key]
        return trace

    def get_constructor_of(self, call_node: astroid.Call) -> Optional[astroid.NodeNG]:
        def _is_constructor_call(ele: astroid.Call):
            if not isinstance(ele, astroid.Call):
                return False
            try:
                inferred = ele.func.infer()
                inferred = next(inferred, None)
            except astroid.InferenceError:
                return False
            if inferred is None:
                return False
            is_constr = isinstance(inferred, astroid.ClassDef)
            return is_constr

        if _is_constructor_call(call_node):
            return call_node
        trace = self.get_trace(call_node)
        last_constr = None
        final_t = get_timestamp_from(call_node)
        last_constr = None
        for ele in trace:
            ele_t = get_timestamp_from(ele)
            if ele_t >= final_t:
                break
            if _is_constructor_call(ele):
                last_constr = ele
        return last_constr

    def get_constructor_kwargs_of(self, call_node: astroid.Call) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_constructor_of`
        and immediately extracts its kwargs.
        """
        constructor = self.get_constructor_of(call_node)
        if constructor is None:
            return None
        kwargs = extract_call_arguments_from_call(
            constructor, self._data_tracer)
        return kwargs

    def get_last_call_of_type(
        self, call_node: astroid.Call, method_name: str | Sequence[str]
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
            func_name = self._name_resolver.get_import_name_of_call(ele)
            if func_name in method_name:
                last_constr = ele
        if last_constr is None:
            raise NoSuchCallException(call_node, method_name)
        return last_constr

    def get_last_call_kwargs_of_type(
        self, call_node: astroid.Call, method_name: str | Sequence[str]
    ) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_last_call_of_type`
        and immediately extracts its kwargs.
        """
        constructor = self.get_last_call_of_type(call_node, method_name)
        if constructor is None:
            return None
        kwargs = extract_call_arguments_from_call(
            constructor, self._data_tracer)
        return kwargs


def _get_name_from_call(call_node: astroid.Call):
    """Helper method to get the root of a call."""
    current = call_node.func
    obj_name = list()
    # NOTE: We can make this assumption because of how we preprocess the code.
    assert isinstance(current, (astroid.Name, astroid.Attribute)
                      ), "failed sanity check"
    while isinstance(current, astroid.Attribute):
        obj_name.append(current.attrname)
        current = current.expr
    obj_name.append(current.name)
    obj_name.reverse()
    return obj_name
