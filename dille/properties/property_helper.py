from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Optional, Any, Tuple

import astroid

from dille.guarantees.calculator import GuaranteeCalculator, GuaranteeRequest
from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.tracing.call_tracer import CallTracer
from dille.util.astroid.name import _resolve_named_object, SUBSCRIPT_NAME_FORMAT
from dille.util.astroid.stringify import stringify
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError

logger = logging.getLogger(__name__)


class CalculatePropertyException(Exception):
    _PREFIX = "Could not calculate property:"

    def __init__(self, *args):
        super().__init__(CalculatePropertyException._PREFIX, *args)


class NoSuchPropertyException(Exception):
    """
    Custom exception type that indicates that the data required to calculate 
    a property does not exist (e.g., a trace does not exist). This does not
    specify an issue by itself and is likely related to a problem somewhere
    else (e.g., the function where we should have added the trace).
    """
    _PREFIX = 'No such property:'

    def __init__(self, *args):
        super().__init__(NoSuchPropertyException._PREFIX, *args)


@dataclass
class CalculatePropertyContext:
    property_name: str
    node_idx: Optional[int] = None
    column_name: Optional[str] = None

    @staticmethod
    def from_context(
            context: "CalculatePropertyContext",
            node_idx: Optional[int] = None,
            column_name: Optional[str] = None
    ) -> "CalculatePropertyContext":
        node_idx = context.node_idx if node_idx is None else node_idx
        column_name = context.column_name if column_name is None else column_name
        return CalculatePropertyContext(
            context.property_name,
            node_idx=node_idx,
            column_name=column_name
        )


class PropertyHelper:
    def __init__(self, data_tracer: DataTracer, call_tracer: CallTracer, guarantee_calculator: GuaranteeCalculator):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._guarantee_calculator = guarantee_calculator
        self._property_calculator = AstroidCommandHelper(
            self, command_prefix="_calculate_property_for_astroid_")
        self._property_resolver = AstroidCommandHelper(
            self, command_prefix="_resolve_property_for_astroid_")

    def get_property(self, node: astroid.NodeNG, prop_name: str) -> Tuple[bool, Any]:
        """
        Implements an error-safe way to access properties,
        if they can be found and calculated. Only use this
        if you want errors to be intercepted.
        """
        context = CalculatePropertyContext(prop_name)
        try:
            prop = self._property_resolver.call(node, context=context)
            return True, prop
        except (NoSuchPropertyException, DilleNotImplementedError) as ex:
            logger.error(
                f'Failed calculating property in context {context} with node {stringify(node)}: {ex}')
            return False, None

    def get_property_unsafe(self, node: astroid.NodeNG, prop_name: str, column_name: str | None = None) -> Any:
        context = CalculatePropertyContext(prop_name, column_name=column_name)
        try:
            prop = self._property_resolver.call(node, context=context)
        except Exception as ex:
            raise CalculatePropertyException(
                "get_property_unsafe", stringify(node), prop_name, column_name, ex)
        return prop

    def get_property_unsafe_from_any_column(self, node: astroid.NodeNG, prop_name: str) -> Any:
        """
        Helper method for the case where the property can be extracted from
        any column (most commonly the number of rows).
        """
        col_context = CalculatePropertyContext("columns", column_name=None)
        columns = self._property_resolver.call(node, context=col_context)
        first_column = columns[0]
        prop_context = CalculatePropertyContext(
            prop_name, column_name=first_column)
        try:
            prop = self._property_resolver.call(node, context=prop_context)
        except Exception as ex:
            raise CalculatePropertyException(
                "get_property_unsafe_from_any_column", stringify(node), prop_name, first_column, ex)
        return prop

    def get_many_properties_unsafe(
        self, node: astroid.NodeNG, prop_names: Sequence[str], column_name: Optional[str] = None
    ) -> Sequence[Any]:
        props = [self.get_property_unsafe(
            node, prop_name, column_name) for prop_name in prop_names]
        return props

    def _resolve_property(self, node, context: CalculatePropertyContext) -> Any:
        """
        Helper method to calculate a property from some named object
        by _finding_ where it is assigned, and recursively calculating/resolving
        the property from its source.

        Simplified, the difference between "resolving" and "calculating" is that,
        given an assignment `a = b`, resolving it looks at `a` whereas calculating
        it looks at `b`. Here, resolving tries to find such an assignment given a
        name `c`, finding its trace and looking for its cached properties, and only
        triggers the calculation process if there is no cached entry.
        """
        try:
            prop = self._property_resolver.call(node, context=context)
        except Exception as ex:
            raise CalculatePropertyException(
                "_resolve_property", stringify(node), context, ex)
        return prop

    def _resolve_property_for_astroid_name(
        self, name_node: astroid.Name, context: CalculatePropertyContext
    ) -> Any:
        # Gets the trace
        trace = self._data_tracer.get_trace(name_node)
        if trace is None:
            raise NoSuchPropertyException(
                f"No trace for {stringify(name_node)}", name_node)
        if not isinstance(trace, DataTrace):
            raise DilleNotImplementedError(
                f"Received unsupported object of type {type(trace)}", trace)
        # Gets the properties
        properties = trace.get_properties_at(name_node)
        if properties is None:
            raise NoSuchPropertyException(
                f"No properties for {stringify(name_node)}", name_node)
        prop_key = (context.column_name, context.node_idx,
                    context.property_name)
        if prop_key in properties:
            # Gets cached properties
            prop = properties[prop_key]
        else:
            # Calculates the properties and caches them.
            prop = self._calculate_property(name_node, trace, context)
            properties[prop_key] = prop
        return prop

    def _resolve_property_for_astroid_subscript(
        self, subscript_node: astroid.Subscript, context: CalculatePropertyContext
    ) -> Any:
        if not isinstance(subscript_node.slice, (astroid.Const, astroid.List)):
            raise DilleNotImplementedError(
                f"No support for Slice: {type(subscript_node.slice)}", subscript_node.slice)

        trace = self._data_tracer.get_trace(subscript_node)
        if trace is None:
            raise NoSuchPropertyException(
                f"No trace for {stringify(subscript_node)}", subscript_node)

        # Finds the trace that's relevant to this node.
        if isinstance(trace, Mapping):
            assert context.column_name is not None
            assert isinstance(subscript_node, astroid.Subscript)
            base_key = _resolve_named_object(subscript_node.value)
            key = SUBSCRIPT_NAME_FORMAT.format(context.column_name)
            key = (*base_key, key)
            if key not in trace:
                raise NoSuchPropertyException(
                    f"No trace from key for {stringify(subscript_node)}, {key}", subscript_node, key)
            trace = trace[key]

        properties = trace.get_properties_at(subscript_node)
        if properties is None:
            # If it doesn't have properties, it's parent object might.
            parent = subscript_node.value
            if not isinstance(parent, astroid.Name):
                raise DilleNotImplementedError(
                    f"No support for {type(parent)}", parent)
            if context.column_name is None and not isinstance(subscript_node.slice, astroid.Const):
                raise DilleNotImplementedError(
                    f"No support for unspecified column with slice: {stringify(subscript_node.slice)}", subscript_node.slice
                )
            if context.column_name is None:
                context.column_name = subscript_node.slice.value
            prop = self._resolve_property(parent, context)
        else:
            # If it has its own properties, we either get them from
            # cache, or we calculate them.
            prop_key = (context.column_name, context.node_idx,
                        context.property_name)
            if prop_key in properties:
                prop = properties[prop_key]
            else:
                prop = self._calculate_property(subscript_node, trace, context)
                properties[prop_key] = prop
        return prop

    def _calculate_property(self, node: astroid.NodeNG, trace: DataTrace, context: CalculatePropertyContext):
        """
        Helper method to calculate a property by recursively calculating/resolving
        the property from its source.

        Simplified, the difference between "resolving" and "calculating" is that,
        given an assignment `a = b`, resolving it looks at `a` whereas calculating
        it looks at `b`. Here, resolving tries to find such an assignment given a
        name `c`, finding its trace and looking for its cached properties, and only
        triggers the calculation process if there is no cached entry.
        """
        # Finds the source
        last_prop = trace.get_properties_at(node)
        if last_prop is None:
            raise NoSuchPropertyException(
                f"No properties for {stringify(node)}", node)
        assign_node = last_prop._node.parent
        node_idx = -1
        if isinstance(assign_node, astroid.Tuple):
            node_idx = assign_node.elts.index(last_prop._node)
            assign_node = assign_node.parent
        if not isinstance(assign_node, (astroid.Assign, astroid.AssignName, astroid.AssignAttr)):
            raise DilleNotImplementedError(
                f"Not an assignment {stringify(node)}", node)

        # Finds source call
        inner_context = CalculatePropertyContext.from_context(
            context, node_idx=node_idx)
        prop = self._property_calculator.call(
            assign_node.value, context=inner_context)
        return prop

    def _calculate_property_for_astroid_call(
        self, call_node: astroid.Call, context: CalculatePropertyContext
    ) -> Any:
        request = GuaranteeRequest(
            call_node, self, context.property_name, context.node_idx, context.column_name)
        prop = self._guarantee_calculator.calculate(request)
        return prop

    def _calculate_property_for_astroid_subscript(
        self, subscript_node: astroid.Subscript, context: CalculatePropertyContext
    ) -> Any:
        if not isinstance(subscript_node.slice, (astroid.Const, astroid.List)):
            raise DilleNotImplementedError(
                f"Slice is not an instance of List/Const {stringify(subscript_node)}", subscript_node)

        if isinstance(subscript_node.slice, astroid.List) and context.column_name is not None:
            if not all(isinstance(ele, astroid.Const) for ele in subscript_node.slice.elts):
                raise DilleNotImplementedError(
                    f"Slice element is not Const {stringify(subscript_node)}", subscript_node)
            assert any(
                context.column_name == ele.value for ele in subscript_node.slice.elts
            ), "Specified column is not present in slice."
            column = context.column_name
        elif isinstance(subscript_node.slice, astroid.Const):
            column = subscript_node.slice.value
        elif context.column_name is None and isinstance(subscript_node.slice, astroid.List):
            assert all(isinstance(ele, astroid.Const)
                       for ele in subscript_node.slice.elts)
            # TODO: I'm not sure if adding edge-cases like is the right thing to do.
            # Limiting it to columns is probably alright as that's intrinsic to the astroid object.
            if context.property_name == "columns":
                columns = [ele.value for ele in subscript_node.slice.elts]
                return columns
            elif context.property_name == "column_count":
                column_count = len(subscript_node.slice.elts)
                return column_count
            raise DilleNotImplementedError(
                f"No support for property `{context.property_name}` when slice"
                + "is `astroid.List` and `column_name` is not specified.", context
            )
        else:
            raise DilleNotImplementedError(
                f"Cannot resolve unsupported subscript type {stringify(subscript_node.slice)}", subscript_node.slice)

        base_key = _resolve_named_object(subscript_node.value)
        col_key = SUBSCRIPT_NAME_FORMAT.format(column)
        col_key = (*base_key, col_key)
        trace = self._data_tracer.get_trace_from_key(col_key)
        if trace is None:
            raise NoSuchPropertyException(
                f"Could not find trace for column '{col_key}' in subscript {stringify(subscript_node)}", col_key, subscript_node)
        inner_context = CalculatePropertyContext.from_context(
            context, column_name=column)
        # HACK: We resolve the property from the subscript node. This is a bit of a hack, but it works for now.
        prop = self._resolve_property(subscript_node, inner_context)
        return prop
