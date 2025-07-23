from collections.abc import Mapping, Sequence
from contextlib import contextmanager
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


class NoSuchProperty:
    def __init__(self, msg: str | None = None):
        self._msg = msg


Property = Any | NoSuchProperty


@dataclass
class CalculatePropertyContext:
    property_name: str
    node_idx: Optional[int] = None
    column_name: Optional[str] = None

    @contextmanager
    def with_attributes(self, node_idx: Optional[int] = None, column_name: Optional[str] = None):
        """
        Context manager to temporarily set the node index and column name for property calculation.
        """
        if node_idx is not None:
            old_node_idx = self.node_idx
            self.node_idx = node_idx
        if column_name is not None:
            old_column_name = self.column_name
            self.column_name = column_name
        try:
            yield
        finally:
            if node_idx is not None:
                self.node_idx = old_node_idx
            if column_name is not None:
                self.column_name = old_column_name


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
        context = CalculatePropertyContext(prop_name)
        prop = self._property_resolver.call(node, context=context)
        if isinstance(prop, NoSuchProperty):
            return False, None
        return True, prop

    def get_property_unsafe(self, node: astroid.NodeNG, prop_name: str, column_name: str | None = None) -> Property:
        context = CalculatePropertyContext(prop_name, column_name=column_name)
        prop = self._property_resolver.call(node, context=context)
        return prop

    def get_property_unsafe_from_any_column(self, node: astroid.NodeNG, prop_name: str) -> Property:
        """
        Helper method for the case where the property can be extracted from
        any column (most commonly the number of rows).
        """
        col_context = CalculatePropertyContext("columns", column_name=None)
        columns = self._property_resolver.call(node, context=col_context)
        first_column = columns[0]
        prop_context = CalculatePropertyContext(
            prop_name, column_name=first_column)
        prop = self._property_resolver.call(node, context=prop_context)
        return prop

    def get_many_properties_unsafe(
        self, node: astroid.NodeNG, prop_names: Sequence[str], column_name: Optional[str] = None
    ) -> Sequence[Property]:
        props = [self.get_property_unsafe(
            node, prop_name, column_name) for prop_name in prop_names]
        return props

    def _resolve_property(self, node, context: CalculatePropertyContext) -> Property:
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
        prop = self._property_resolver.call(node, context=context)
        return prop

    def _resolve_property_for_astroid_name(
        self, name_node: astroid.Name, context: CalculatePropertyContext
    ) -> Property:
        # Gets the trace
        trace = self._data_tracer.get_trace(name_node)
        if trace is None:
            return NoSuchProperty(f"No trace for {name_node}")
        if not isinstance(trace, DataTrace):
            raise DilleNotImplementedError(
                f"Received unsupported object of type {type(trace)}")
        # Gets the properties
        properties = trace.get_properties_at(name_node)
        if properties is None:
            return NoSuchProperty(f"No properties for {name_node}")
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
    ) -> Property:
        if not isinstance(subscript_node.slice, (astroid.Const, astroid.List)):
            raise DilleNotImplementedError(
                f"No support for Slice: {type(subscript_node.slice)}")

        trace = self._data_tracer.get_trace(subscript_node)
        if trace is None:
            return NoSuchProperty(f"No trace for {stringify(subscript_node)}")

        # Finds the trace that's relevant to this node.
        if isinstance(trace, Mapping):
            assert context.column_name is not None
            assert isinstance(subscript_node, astroid.Subscript)
            base_key = _resolve_named_object(subscript_node.value)
            key = SUBSCRIPT_NAME_FORMAT.format(context.column_name)
            key = (*base_key, key)
            if key not in trace:
                return NoSuchProperty(f"No trace from key for {stringify(subscript_node)}, {key}")
            trace = trace[key]

        properties = trace.get_properties_at(subscript_node)
        if properties is None:
            # If it doesn't have properties, it's parent object might.
            parent = subscript_node.value
            if not isinstance(parent, astroid.Name):
                raise DilleNotImplementedError(
                    f"No support for {type(parent)}")
            if context.column_name is None and not isinstance(subscript_node.slice, astroid.Const):
                raise DilleNotImplementedError(
                    f"No support for unspecified column with slice: {stringify(subscript_node.slice)}"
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
            return NoSuchProperty(f"No properties for {stringify(node)}")
        assign_node = last_prop._node.parent
        node_idx = -1
        if isinstance(assign_node, astroid.Tuple):
            node_idx = assign_node.elts.index(last_prop._node)
            assign_node = assign_node.parent
        if not isinstance(assign_node, (astroid.Assign, astroid.AssignName, astroid.AssignAttr)):
            return NoSuchProperty(f"Not an assignment {stringify(node)}")

        # Finds source call
        with context.with_attributes(node_idx=node_idx):
            success, prop = self._property_calculator.safe_call(
                assign_node.value, context=context)
        if not success:
            return NoSuchProperty(f"Failed property calculation for {stringify(assign_node)} and {context}")
        return prop

    def _calculate_property_for_astroid_call(
        self, call_node: astroid.Call, context: CalculatePropertyContext
    ) -> Property:
        request = GuaranteeRequest(
            call_node, self, context.property_name, context.node_idx, context.column_name)
        success, prop = self._guarantee_calculator.calculate(request)
        if not success:
            s_call = stringify(call_node)
            return NoSuchProperty(f"Failed property calculation for {s_call} and {request}")
        return prop

    def _calculate_property_for_astroid_subscript(
        self, subscript_node: astroid.Subscript, context: CalculatePropertyContext
    ) -> Property:
        if not isinstance(subscript_node.slice, (astroid.Const, astroid.List)):
            return NoSuchProperty(f"Slice is not an instance of List/Const {stringify(subscript_node)}")

        if isinstance(subscript_node.slice, astroid.List) and context.column_name is not None:
            if not all(isinstance(ele, astroid.Const) for ele in subscript_node.slice.elts):
                raise DilleNotImplementedError(
                    f"Slice element is not Const {stringify(subscript_node)}")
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
                + "is `astroid.List` and `column_name` is not specified."
            )
        else:
            msg = f"Cannot resolve unsupported subscript type {stringify(subscript_node.slice)}"
            logger.warning(msg)
            return NoSuchProperty(msg)

        base_key = _resolve_named_object(subscript_node.value)
        col_key = SUBSCRIPT_NAME_FORMAT.format(column)
        col_key = (*base_key, col_key)
        trace = self._data_tracer.get_trace_from_key(col_key)
        if trace is None:
            msg = f"Could not find trace for column '{col_key}' in subscript {stringify(subscript_node)}"
            logger.warning(msg)
            return NoSuchProperty(msg)
        with context.with_attributes(column_name=column):
            # We resolve the property from the subscript node.
            # This is a bit of a hack, but it works for now.
            prop = self._resolve_property(subscript_node, context)
        return prop
