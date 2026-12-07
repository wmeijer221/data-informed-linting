import logging
from collections.abc import Collection, Generator, Sequence
from typing import Optional, Tuple, TypeAlias

import astroid
import astroid.nodes as nodes

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.astroid_tools.node_to_string import node_to_string
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.exceptions.dille_exception import DilleException
from dille.tracing.data_tracer import DataTrace, DataTraceException, format_as_subscript
from dille.util.check_type import check_type
from dille.util.dicts.safe_dict import SafeDict

logger = logging.getLogger(__name__)

NameType: TypeAlias = nodes.Subscript | nodes.Name | nodes.AssignName | nodes.AssignAttr | nodes.Attribute
# The name of an object, whose root is its canonical name or, when the root's object can't be identified, its name.
CallTraceKey: TypeAlias = Tuple[nodes.AssignName | str, ...]


class CallTracerException(DilleAstroidNodeException):
    """Error that's raised when the CallTracer fails."""


class NoSuchCallException(DilleException):
    """Error that's raised when the requested call does not exist."""


# TODO: This exception is almost useless as it's immediately
# encapsulated in a CallTracerException. We can probably remove this.


class CallTracer(AstroidCommandHelper[None]):
    def __init__(self, state: CheckerState):
        self._state = state
        self._call_trace = SafeDict[CallTraceKey, list](default_value=list)
        super().__init__(command_prefix="_add_trace_for_")

    @raise_as(CallTracerException)
    def add_trace(self, node: nodes.NodeNG):
        trace = self.invoke_command(node)
        return trace

    def _add_trace_for_call(self, call_node: nodes.Call):
        key = self._get_key_of_call(call_node)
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
                if not isinstance(targ, NameType):
                    raise TypeError(f"Expected NameType for targ, received {type(targ)}")
                key = self._get_key_of_named_object(targ)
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
            if not isinstance(targ, NameType):
                raise TypeError(f"Expected NameType for targ, received {type(targ)}")
            key = self._get_key_of_named_object(targ)
            self._call_trace[key].append(call_node)

    @raise_as(CallTracerException)
    def get_trace(self, call_node: nodes.Call) -> Sequence[nodes.NodeNG]:
        """
        Returns the calls made on the object that the call is made on, in the order of the script. These include the calls
        made through each alias of the object (e.g., `model.fit(X, y)` after `model = rf` for `rf.predict(X)`), but not
        the calls made on another object that one of its names refers to at another time.
        """
        key = self._get_key_of_call(call_node)
        trace = self._call_trace[key]
        return trace

    def _get_key_of_call(self, call_node: nodes.Call) -> CallTraceKey:
        """Returns the key of the object that the call is made on (e.g., `model` in `model.fit(X, y)`)."""
        name = _get_name_from_call(call_node)
        if len(name) == 1:
            # A function that is called by its name (e.g., `print(x)`) isn't called on an object; these calls share a trace.
            return tuple()
        # The object is the called attribute's owner (e.g., `model` in `model.fit`).
        called_attribute = check_type(call_node.func, nodes.Attribute)
        root = _get_root_name(called_attribute)
        key = self._get_key(root, name[:-1])
        return key

    def _get_key_of_named_object(self, node: NameType) -> CallTraceKey:
        """Returns the key of a named object, such as an assignment target (e.g., `model.named_steps`)."""
        name = _resolve_named_object(node)
        root = _get_root_name(node)
        key = self._get_key(root, name)
        return key

    def _get_key(self, root: nodes.Name | nodes.AssignName, name: Sequence[str]) -> CallTraceKey:
        """
        Returns the key of a named object: its name (e.g., `("model", "named_steps")` for `model.named_steps`), where the
        name of its root is replaced by the root's canonical name. This way, the calls made through each alias of an object
        (e.g., `model.fit(X, y)` after `model = rf`) are traced together, and a name that is rebound (e.g., the variable of
        an unrolled loop) is traced with the object that it refers to at the time. A name that is assigned the result of a
        call refers to a new object, even when the call returns its receiver (e.g., `model = model.fit(X, y)`), as the
        methods that do so aren't known.
        """
        canonical_root = self._resolve_canonical_root(root)
        key = (canonical_root, *name[1:])
        return key

    def _resolve_canonical_root(self, root: nodes.Name | nodes.AssignName) -> nodes.AssignName | str:
        """Returns the canonical name of the root of a named object, or its name when its object can't be identified."""
        root_name = root.name
        if not self._state.data_tracer.trace_exists(root):
            # The script doesn't assign the name (e.g., a module, or the variable of a loop that isn't unrolled).
            return root_name
        try:
            canonical_root = self._state.data_tracer.resolve_to_canonical_name_node(root)
        except DataTraceException:
            # The name's object can't be identified (e.g., the name is an alias of a name that the script doesn't assign).
            logger.debug(f"Tracing the calls on {root_name} by its name, as its canonical name can't be resolved.")
            return root_name
        return canonical_root

    @raise_as(CallTracerException)
    def get_constructor_of(self, node: nodes.Call, constructor_name: Optional[str] = None) -> Optional[nodes.NodeNG]:
        is_constructor = _is_constructor(node, constructor_name)
        if is_constructor is True:
            return node

        # We resolve the name to its last assignment,
        # and test if that's the constructor.
        if not isinstance(node.func, nodes.Name | nodes.Attribute):
            raise TypeError(f"Expected nodes.Name | nodes.Attribute for node.func, received {type(node.func)}")
        current = node.func
        while isinstance(current, nodes.Attribute):
            current = current.expr
        if not isinstance(current, nodes.Name):
            raise NotImplementedError(f"Identifying constructor with type {type(current)}.")
        trace = self._state.data_tracer.get_trace(current)
        if not isinstance(trace, DataTrace):
            raise TypeError(f"Expected DataTrace for trace, received {type(trace)}")
        # The canonical name follows each alias of the object, including tuple aliases (e.g., `a` in `a, b = x, y`).
        canonical_name = self._state.data_tracer.resolve_to_canonical_name_node(current)
        constr_call = self._state.data_tracer.resolve_to_assigned_value_node(canonical_name)
        if constr_call is None:
            raise TypeError("constr_call cannot be None.")
        if not isinstance(constr_call, nodes.Call):
            raise TypeError(f"Expected nodes.Call for constr_call, received {type(constr_call)}")
        is_constructor = _is_constructor(constr_call, constructor_name)
        if is_constructor is None or not is_constructor:
            raise NoSuchCallException(f"Constructor for {node_to_string(node)}, where {constructor_name=}.")
        return constr_call

    @raise_as(CallTracerException)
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

    @raise_as(CallTracerException)
    def get_constructor_kwargs_of(self, call_node: nodes.Call) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_constructor_of`
        and immediately extracts its kwargs.
        """
        constructor = self.get_constructor_of(call_node)
        if constructor is None:
            return None
        if not isinstance(constructor, nodes.Call):
            raise TypeError(f"Expected nodes.Call for constructor, received {type(constructor)}")
        kwargs = self._state.node_kwarg_resolver.get(constructor)
        return kwargs

    @raise_as(CallTracerException)
    def get_last_call_of_type(
        self, call_node: nodes.Call, method_name: str | Collection[str], *, inclusive: bool = False
    ) -> nodes.Call | None:
        """
        Returns the last call to any of the specified methods. If no such
        call exists, it raises an exception. This method generally assumeds
        fully specified names (i.e., including package names, etc.), for
        example, `sklearn.preprocessing.StandardScaler.fit`, but also allows
        wildcards, for example `*.fit`, which will capture anything ending
        with fit.
        """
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
            if (not inclusive and ele_t >= final_t) or (inclusive and ele_t > final_t):
                break
            if not isinstance(ele, nodes.Call):
                continue
            func_name = self._state.call_name_resolver.resolve(ele)
            if func_name in full_method_names:
                last_constr = ele
            else:
                if not isinstance(func_name, str):
                    raise TypeError(f"Expected str for func_name, received {type(func_name)}")
                partial_match = any(func_name.endswith(partial_name) for partial_name in partial_method_names)
                if partial_match:
                    last_constr = ele

        if last_constr is None:
            raise NoSuchCallException(call_node, method_name)
        if not isinstance(last_constr, nodes.Call):
            raise TypeError("last_constr must be astroid.nodes.Call")
        return last_constr

    @raise_as(CallTracerException)
    def get_last_call_kwargs_of_type(self, call_node: nodes.Call, method_name: str | Sequence[str]) -> Optional[EnrichedKwargs]:
        """
        Helper method that calls `get_last_call_of_type`
        and immediately extracts its kwargs.
        """
        constructor = self.get_last_call_of_type(call_node, method_name)
        if constructor is None:
            return None
        kwargs = self._state.node_kwarg_resolver.get(constructor)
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
    if not isinstance(call_node.func, nodes.Name | nodes.Attribute):
        raise TypeError(f"Expected nodes.Name | nodes.Attribute for call_node.func, received {type(call_node.func)}")
    current = call_node.func
    while isinstance(current, nodes.Attribute):
        obj_name.append(current.attrname)
        current = current.expr
    if not isinstance(current, nodes.Name):
        raise TypeError(f"Expected nodes.Name for current, received {type(current)}")
    obj_name.append(current.name)
    obj_name.reverse()
    return obj_name


def _get_named_object(node: NameType) -> Generator[str, None, None]:
    """Helper method to get the full named object."""
    if isinstance(node, nodes.Subscript):
        if not isinstance(node.slice, nodes.Const):
            raise NotImplementedError("Cannot build name with slice", node.slice)
        if not isinstance(node.value, NameType):
            raise TypeError(f"Expected NameType for node.value, received {type(node.value)}")
        keys = _resolve_named_object(node.value)
        yield from keys
        yield format_as_subscript(node.slice.value)
    elif isinstance(node, nodes.Attribute | nodes.AssignAttr):
        if not isinstance(node.expr, NameType):
            raise TypeError(f"Expected NameType for node.expr, received {type(node.expr)}")
        keys = _resolve_named_object(node.expr)
        yield from keys
        yield node.attrname
    elif isinstance(node, nodes.Name | nodes.AssignName):
        yield node.name
    else:
        raise NotImplementedError("Cannot build name with type", node)


def _resolve_named_object(node: NameType) -> Tuple[str, ...]:
    name = _get_named_object(node)
    name = tuple(name)
    return name


def _get_root_name(node: NameType) -> nodes.Name | nodes.AssignName:
    """Returns the name at the root of a named object (e.g., `model` in `model.named_steps`)."""
    current = node
    while isinstance(current, nodes.Subscript | nodes.Attribute | nodes.AssignAttr):
        current = current.value if isinstance(current, nodes.Subscript) else current.expr
    root = check_type(current, (nodes.Name, nodes.AssignName))
    return root
