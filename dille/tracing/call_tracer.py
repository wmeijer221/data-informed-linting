import logging
from collections.abc import Sequence
from typing import Optional

import astroid
import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.enriched_kwargs import EnrichedKwargs, extract_call_arguments_from_call
from dille.astroid.name import resolve_named_object
from dille.astroid.node_timestamp import get_timestamp_from
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.tracing.data_tracer import DataTracer
from dille.util.dicts.safe_dict import SafeDict

logger = logging.getLogger(__name__)


class NoSuchCallException(DilleException):
    pass


class CallTracer:
    def __init__(self, data_tracer: DataTracer):
        self._data_tracer = data_tracer
        self._call_trace = SafeDict[tuple, list](default_value=list)
        self._add_trace_for = AstroidCommandHelper(invoker=self, command_prefix="_add_trace_for_")
        self._name_resolver = CallNameResolver(self._data_tracer)

    def _add_trace_for_call(self, call_node: nodes.Call):
        obj_name = _get_name_from_call(call_node)
        key = (*obj_name[:-1],)
        self._call_trace[key].append(call_node)

    def _add_trace_for_assign(self, assign_node: nodes.Assign):
        call_node = assign_node.value
        if not isinstance(call_node, nodes.Call):
            return
        for target in assign_node.targets:

            if isinstance(target, nodes.Tuple):
                real_targets = target.elts
            else:
                real_targets = [target]

            for targ in real_targets:
                key = resolve_named_object(targ)
                self._call_trace[key].append(call_node)

    def _add_trace_for_annassign(self, ann_assign_node: nodes.AnnAssign):
        call_node = ann_assign_node.value
        if not isinstance(call_node, nodes.Call):
            return
        target = ann_assign_node.target
        if isinstance(target, nodes.Tuple):
            real_targets = target.elts
        else:
            real_targets = [target]
        for targ in real_targets:
            key = resolve_named_object(targ)
            self._call_trace[key].append(call_node)

    def add_trace(self, node: nodes.Call | nodes.Assign | nodes.AnnAssign):
        trace = self._add_trace_for(node)
        return trace

    def get_trace(self, call_node: nodes.Call) -> Sequence[nodes.NodeNG]:
        obj_name = _get_name_from_call(call_node)
        key = (*obj_name[:-1],)
        trace = self._call_trace[key]
        return trace

    def get_constructor_of(self, call_node: nodes.Call) -> Optional[nodes.NodeNG]:
        def _is_constructor_call(ele: nodes.Call):
            if not isinstance(ele, nodes.Call):
                # TODO: Should probably throw an exception, as it's a lack of support issue.
                return False
            try:
                inferred = ele.func.infer()
                inferred = next(inferred, None)
            except astroid.InferenceError:
                return False
            if inferred is None:
                return False
            is_constr = isinstance(inferred, nodes.ClassDef)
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

    def get_constructor_kwargs_of_unsafe(self, call_node: nodes.Call) -> EnrichedKwargs:
        """
        Wrapper for `get_constructor_kwargs_of` that raises an error when the built kwargs is `None`

        :param call_node: The call node for which the kwargs are calculated.
        :type call_node: nodes.Call
        :return: The kwargs of the specified call node.
        :rtype: EnrichedKwargs
        """
        kwargs = self.get_constructor_kwargs_of(call_node)
        if kwargs is None:
            raise DilleException(f"Could not find kwargs for call node {call_node}")
        return kwargs

    def get_constructor_kwargs_of(self, call_node: nodes.Call) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_constructor_of`
        and immediately extracts its kwargs.
        """
        constructor = self.get_constructor_of(call_node)
        if constructor is None:
            return None
        kwargs = extract_call_arguments_from_call(constructor, self._data_tracer)
        return kwargs

    def get_last_call_of_type(self, call_node: nodes.Call, method_name: str | Sequence[str]) -> Optional[nodes.Call]:
        """
        Returns the last call to any of the specified methods. If no such
        call exists, it raises an exception. This method generally assumeds
        fully specified names (i.e., including package names, etc.), for
        example, `sklearn.preprocessing.StandardScaler.fit`, but also allows
        wildcards, for example `*.fit`, which will capture anything ending
        with fit.
        """
        # TODO: This fails when the value is renamed at some point; e.g., `a = Constr(); b = a`
        # where we try to find the constructor of `b`.
        if isinstance(method_name, str):
            all_method_names = set((method_name,))
        else:
            all_method_names = set(method_name)
        full_method_names = {name for name in all_method_names if not name.startswith("*")}
        partial_method_names = {name[1:] for name in all_method_names if name not in full_method_names}
        trace = self.get_trace(call_node)
        final_t = get_timestamp_from(call_node)
        last_constr = None
        for ele in trace:
            ele_t = get_timestamp_from(ele)
            if ele_t >= final_t:
                break
            if not isinstance(ele, nodes.Call):
                continue
            func_name = self._name_resolver.resolve(ele)
            if func_name in full_method_names:
                last_constr = ele
            else:
                partial_match = any(func_name.endswith(partial_name) for partial_name in partial_method_names)
                if partial_match:
                    last_constr = ele

        if last_constr is None:
            raise NoSuchCallException(call_node, method_name)
        if not isinstance(last_constr, nodes.Call):
            raise ValueError("last_constr must be astroid.nodes.Call")
        return last_constr

    def get_last_call_kwargs_of_type(self, call_node: nodes.Call, method_name: str | Sequence[str]) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_last_call_of_type`
        and immediately extracts its kwargs.
        """
        constructor = self.get_last_call_of_type(call_node, method_name)
        if constructor is None:
            return None
        kwargs = extract_call_arguments_from_call(constructor, self._data_tracer)
        return kwargs


def _get_name_from_call(call_node: nodes.Call):
    """Helper method to get the root of a call."""
    obj_name = list()
    # NOTE: We can make this assumption because of how we preprocess the code.
    if not isinstance(call_node.func, (nodes.Name, nodes.Attribute)):
        raise DilleNotImplementedError(
            f"Unsupported call_node.func type {type(call_node.func)};"
            "supported root types are astroid.nodes.Name, astroid.nodes.Attribute."
        )
    root = call_node.func
    while isinstance(root, nodes.Attribute):
        obj_name.append(root.attrname)
        root = root.expr
    if not isinstance(root, (nodes.Name)):
        raise DilleNotImplementedError(f"Unsupported root type {type(root)};" "supported root types are astroid.nodes.Name.")
    obj_name.append(root.name)
    obj_name.reverse()
    return obj_name
