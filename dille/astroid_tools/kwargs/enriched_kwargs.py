import logging
from typing import Any, Type, overload

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.function_interface import get_function_interface
from dille.astroid_tools.kwargs.kwargs import Kwarg, Kwargs, _is_astroid_kwarg_entry, build_kwargs_from_call
from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.tracing.column_attributes import is_column_attribute
from dille.tracing.data_tracer import DataTracer
from dille.util.depricated import dille_deprecated
from dille.util.importing.dynamic_imports import import_method

logger = logging.getLogger(__name__)


class EnrichedKwargs(Kwargs):
    """
    Wrapper class for `Kwargs` that enriches its functionality by using
    Dille data tracing to resolve constants and names.
    """

    def __init__(self, kwargs: dict[str, Kwarg], data_tracer: DataTracer):
        super().__init__(kwargs)
        self._data_tracer = data_tracer

    @classmethod
    def from_kwargs(cls, kwargs: Kwargs, data_tracer: DataTracer) -> "EnrichedKwargs":
        inst = cls(kwargs._kwargs, data_tracer)
        return inst

    def get[TReturn](self, *, keyword: str, obj_type: Type[TReturn] = object) -> TReturn:
        """
        Returns an argument, where a name is replaced by the `AssignName` of the object that it refers to (see
        `DataTracer.resolve_to_canonical_name_node`), which identifies that object: use it to compare arguments. Don't
        request the properties of such a name, as they are resolved where it is assigned, which ignores the columns that
        are assigned between there and the call (e.g., `df["a"] = ...`); use `get_node` for that instead.
        TODO: Use one accessor once the data tracer represents an object and its columns as one object (#168).
        """
        argument = super().get(keyword=keyword)
        if isinstance(argument, AstroidName):
            argument = self._data_tracer.resolve_to_canonical_name_node(argument)
        if not isinstance(argument, obj_type):
            raise TypeError(f"Expected {obj_type}, recieved {type(argument)}")
        return argument

    def get_node[TNode: nodes.NodeNG](self, *, keyword: str, node_type: Type[TNode] = nodes.NodeNG) -> TNode:
        """
        Return an astroid argument without resolving names through the data tracer, i.e., as it appears at the call.
        Request the properties of data arguments with it, so that they are resolved at the call.
        Raises a `TypeError` when the returned object is not a `NodeNG` object.
        """
        argument = super().get(keyword=keyword)
        if not isinstance(argument, node_type):
            raise TypeError(f'Expected {node_type} for "{keyword}", received {type(argument)}.')
        return argument

    def get_const(self, *, keyword: str) -> Any:
        # NOTE: Signed literals such as `-5` are `nodes.UnaryOp`, not `nodes.Const`, so they are not resolved
        # here and raise `NotImplementedError`. Consequently, hyperparameter rules don't fire for negative
        # literals (e.g., `RandomForestClassifier(n_estimators=-5)`). This is a deliberate gap: such values are
        # a type-checking concern, which Dille doesn't cover, and scikit-learn raises an exception for most of
        # them at runtime anyway (parameter validation).
        argument = self._get_value(keyword)
        if isinstance(argument, nodes.Const):
            return argument.value
        elif isinstance(argument, AstroidName):
            argument = self._get_const_through_name_resolve(argument)
            return argument
        elif _is_astroid_kwarg_entry(argument):
            raise NotImplementedError(f"No support for resolving astroid objects other than Name; received: {type(argument)}")
        else:
            return argument

    def get_value[TNode: nodes.NodeNG](self, *, keyword: str, node_type: Type[TNode] = nodes.NodeNG) -> TNode:
        """
        Return the value of an argument. Similar to `get_node`; however, it automatically resolves it to the
        assigned value if the argument is an AstroidName object (i.e., you don't have to resolve names yourself
        after retrieving the argument).
        """
        argument = self.get_node(keyword=keyword)
        if isinstance(argument, AstroidName):
            argument = self._data_tracer.resolve_to_assigned_value_node(argument)
        if not isinstance(argument, node_type):
            raise TypeError(f"Expected {node_type}, received {type(argument)}")
        return argument

    def _get_const_through_name_resolve(self, node: AstroidName) -> str:
        resolved_name = self._data_tracer.resolve_to_assigned_value_node(node)
        if not isinstance(resolved_name, nodes.Const):
            raise NotImplementedError("Extracting constant from type", resolved_name)
        const = resolved_name.value
        return const


@dille_deprecated("use `build_enriched_kwargs`")
def build_enriched_kwargs_from_call(node: nodes.Call, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs:
    # TODO: Replace all calls to this with `build_enriched_kwargs` (#106).
    return build_enriched_kwargs(node, state, set_defaults)


@dille_deprecated("use `build_enriched_kwargs`")
def build_enriched_kwargs_from_subscript(node: nodes.Subscript, state: CheckerState) -> EnrichedKwargs:
    # TODO: Replace all calls to this with `build_enriched_kwargs` (#106).
    return build_enriched_kwargs(node, state)


@overload
def build_enriched_kwargs(node: nodes.Call, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs: ...


@overload
def build_enriched_kwargs(node: nodes.Subscript, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs: ...


@overload
def build_enriched_kwargs(node: nodes.Attribute, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs: ...


def build_enriched_kwargs(
    node: nodes.Call | nodes.Subscript | nodes.Attribute, state: CheckerState, set_defaults: bool = True
) -> EnrichedKwargs:
    if isinstance(node, nodes.Call):
        return _build_enriched_kwargs_from_call(node, state, set_defaults)
    elif isinstance(node, nodes.Subscript):
        return _build_enriched_kwargs_from_subscript(node, state)
    elif is_column_attribute(node, state):
        return _build_enriched_kwargs_from_column_attribute(node, state)
    else:
        raise TypeError("Expected nodes.Call | nodes.Subscript, or an attribute that is a column, recieved", type(node))


def _build_enriched_kwargs_from_call(node: nodes.Call, state: CheckerState, set_defaults: bool = True) -> EnrichedKwargs:
    """Factory method to create `EnrichedKwargs` intead of `Kwargs` objects."""
    # TODO: Building enriched kwargs ad hoc spreads the CheckerState everywhere (#106).

    # TODO: We can't utilize caching here right now, so it's disabled, but it would be better if we did (#106).
    func_id = state.call_name_resolver.resolve(node)
    if func_id is None:
        raise RuntimeError("Could not find function ID")
    func = import_method(func_id)
    func_interface = get_function_interface(func)
    kwargs = build_kwargs_from_call(node, func_interface, set_defaults)
    kwargs = EnrichedKwargs(kwargs=kwargs._kwargs, data_tracer=state.data_tracer)
    return kwargs


def _build_enriched_kwargs_from_subscript(node: nodes.Subscript, state: CheckerState) -> EnrichedKwargs:
    """Factory method to create `EnrichedKwargs` intead of `Kwargs` objects."""
    kwargs = {"self": Kwarg(node.value), "slice": Kwarg(node.slice)}
    enriched_kwargs = EnrichedKwargs(kwargs=kwargs, data_tracer=state.data_tracer)
    return enriched_kwargs


def _build_enriched_kwargs_from_column_attribute(node: nodes.Attribute, state: CheckerState) -> EnrichedKwargs:
    """
    Builds the arguments of a column that is read as an attribute (e.g., `df.a`) as those of its subscript (`df["a"]`),
    as pandas reads it: the frame, and the column's label as the slice.
    """
    # The label isn't a node of the tree, so a literal at the position of the attribute stands in for it.
    label = nodes.Const(
        node.attrname,
        lineno=node.lineno,
        col_offset=node.col_offset,
        parent=node,
        end_lineno=node.end_lineno,
        end_col_offset=node.end_col_offset,
    )
    kwargs = dict(self=Kwarg(node.expr), slice=Kwarg(label))
    enriched_kwargs = EnrichedKwargs(kwargs=kwargs, data_tracer=state.data_tracer)
    return enriched_kwargs
