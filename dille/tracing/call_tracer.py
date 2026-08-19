import logging
from collections.abc import Generator, Sequence
from typing import Optional, Tuple, TypeAlias

import astroid
import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.kwargs.enriched_kwargs import EnrichedKwargs, build_enriched_kwargs_from_call
from dille.astroid.node_timestamp import get_timestamp_from
from dille.astroid.node_to_string import node_to_string
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.tracing.data_tracer import DataTrace, DataTracer, format_as_subscript
from dille.util.dicts.safe_dict import SafeDict

logger = logging.getLogger(__name__)

NameType: TypeAlias = nodes.Subscript | nodes.Name | nodes.AssignName | nodes.AssignAttr | nodes.Attribute


class NoSuchCallException(DilleException):
    pass


class CallTracer(AstroidCommandHelper[None]):
    def __init__(self, data_tracer: DataTracer):
        self._data_tracer = data_tracer
        self._call_trace = SafeDict[tuple, list](default_value=list)
        self._name_resolver = CallNameResolver(self._data_tracer)
        super().__init__(command_prefix="_add_trace_for_")

    def add_trace(self, node: nodes.NodeNG):
        trace = self.invoke_command(node)
        return trace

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
                assert isinstance(targ, NameType), type(targ)
                key = _resolve_named_object(targ)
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
            assert isinstance(targ, NameType), type(targ)
            key = _resolve_named_object(targ)
            self._call_trace[key].append(call_node)

    def get_trace(self, call_node: nodes.Call) -> Sequence[nodes.NodeNG]:
        obj_name = _get_name_from_call(call_node)
        key = (*obj_name[:-1],)
        trace = self._call_trace[key]
        return trace

    def get_constructor_of(self, node: nodes.Call, constructor_name: Optional[str] = None) -> Optional[nodes.NodeNG]:
        is_constructor = _is_constructor(node, constructor_name)
        if is_constructor is True:
            return node

        # We resolve the name to its last assignment,
        # and test if that's the constructor.
        assert isinstance(node.func, nodes.Name | nodes.Attribute), type(node.func)
        current = node.func
        while isinstance(current, nodes.Attribute):
            current = current.expr
        if not isinstance(current, nodes.Name):
            raise DilleNotImplementedError(f"Identifying constructor with type {type(current)}.")
        trace = self._data_tracer.get_trace(current)
        assert isinstance(trace, DataTrace), type(trace)
        constr_call = self._data_tracer.resolve_to_assigned_value_node(current)
        assert isinstance(constr_call, nodes.Call), type(constr_call)
        is_constructor = _is_constructor(constr_call, constructor_name)
        if is_constructor is None or not is_constructor:
            raise NoSuchCallException(f"Constructor for {node_to_string(node)}, where {constructor_name=}.")
        return constr_call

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
        assert isinstance(constructor, nodes.Call), type(constructor)
        kwargs = build_enriched_kwargs_from_call(node=constructor, data_tracer=self._data_tracer)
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
                assert isinstance(func_name, str), type(func_name)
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
        kwargs = build_enriched_kwargs_from_call(constructor, self._data_tracer)
        return kwargs


def _is_constructor(node: nodes.Call, constructor_name: str | None) -> bool | None:
    is_constructor = _fast_is_constructor_call(node, constructor_name)
    if is_constructor is not None:
        return is_constructor
    is_constructor = _slow_is_constructor_call(node)
    return is_constructor


def _fast_is_constructor_call(call_node: nodes.Call, constructor_name: str | None) -> bool | None:
    if constructor_name is None:
        return None
    name = _get_name_from_call(call_node)
    name = ".".join(name)
    is_constructor = name == constructor_name
    return is_constructor


def _slow_is_constructor_call(ele: nodes.Call) -> bool | None:
    try:
        inferred = ele.func.infer()
        inferred = next(inferred, None)
    except astroid.InferenceError:
        return None
    if inferred is None:
        return None
    is_constr = isinstance(inferred, nodes.ClassDef)
    return is_constr


def _get_name_from_call(call_node: nodes.Call) -> list[str]:
    """Helper method to get the root of a call."""
    obj_name = list()
    # NOTE: We can make this assumption because of how we preprocess the code.
    assert isinstance(call_node.func, nodes.Name | nodes.Attribute), type(call_node.func)
    current = call_node.func
    while isinstance(current, nodes.Attribute):
        obj_name.append(current.attrname)
        current = current.expr
    assert isinstance(current, nodes.Name), type(current)
    obj_name.append(current.name)
    obj_name.reverse()
    return obj_name


def _get_named_object(node: NameType) -> Generator[str, None, None]:
    """Helper method to get the full named object."""
    if isinstance(node, nodes.Subscript):
        if not isinstance(node.slice, nodes.Const):
            raise DilleNotImplementedError("Cannot build name with slice", node.slice)
        assert isinstance(node.value, NameType), type(node.value)
        keys = _resolve_named_object(node.value)
        yield from keys
        yield format_as_subscript(node.slice.value)
    elif isinstance(node, nodes.Attribute | nodes.AssignAttr):
        assert isinstance(node.expr, NameType), type(node.expr)
        keys = _resolve_named_object(node.expr)
        yield from keys
        yield node.attrname
    elif isinstance(node, nodes.Name | nodes.AssignName):
        yield node.name
    else:
        raise DilleNotImplementedError("Cannot build name with type", node)


def _resolve_named_object(node: NameType) -> Tuple[str, ...]:
    name = _get_named_object(node)
    name = tuple(name)
    return name
