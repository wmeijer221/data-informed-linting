import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Optional, Tuple

import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.node_timestamp import get_root_timestamp
from dille.astroid.types import AstroidName
from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculator, GuaranteeRequest
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTrace, DataTracer, format_as_subscript

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, frozen=True)
class _Property:
    name: str
    value: Any


@dataclass(kw_only=True, frozen=True)
class _CalculatePropertyContext:
    node: nodes.NodeNG
    property_name: str
    node_idx: Optional[int] = None
    column_name: Optional[str] = None

    def __post_init__(self):
        if self.property_name is None or len(self.property_name) == 0:
            raise Exception("Property name cannot be None and must be non-empty.")
        if self.node_idx is not None and self.node_idx < 0:
            raise Exception("If node_idx is not None, it must be greater or equal to zero.")

    def __hash__(self) -> int:
        if isinstance(self.property_name, str):
            frozen_props = [self.property_name]
        frozen_props = frozenset(frozen_props)
        key = (id(self.node), frozen_props, self.node_idx, self.column_name)
        key = hash(key)
        return key

    def __eq__(self, value: object) -> bool:
        eq = hash(self) == hash(value)
        return eq

    def get_property_key(self) -> Tuple[str | int | None, ...]:
        key = (self.column_name, self.node_idx, self.property_name)
        return key


COLUMNS_NAME = "columns"


class PropertyResolver(AstroidCommandHelper[_Property]):
    def __init__(
        self,
        data_tracer: DataTracer,
        call_tracer: CallTracer,
        guarantee_calculator: GuaranteeCalculator,
        config: DatasetApiConflictCheckerConfig,
    ):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._guarantee_calculator = guarantee_calculator
        self._config = config
        super().__init__(invoker=self, command_prefix="_resolve_property_for_")

    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: str | Sequence[str],
        column_name: Optional[str] = None,
        with_any_column: bool = False,
    ) -> Any | list[Any]:
        """
        Implements the main logic to retrieve properties through the control/data flow.
        The `node` is the object for which the properties are retrieved, `properties` specifies
        what single/multiple properties you want to retrieve, `column_name` for which feature
        in the dataset you want to retrieve the property (if None, we pick the first feature of
        the dataset), and `suppress_exception` allows you to ignore any errors, and just retrieve,
        `None` instead when the retrieval process fails.
        """

        # We're getting the property with an arbitrary (i.e., the first) column.
        if with_any_column:
            col_context = _CalculatePropertyContext(node=node, property_name=COLUMNS_NAME, node_idx=None, column_name=None)
            columns = self._resolve_property(col_context)
            assert isinstance(columns.value, Sequence), type(columns.value)
            column_name = columns.value[0]
            assert isinstance(column_name, str), type(column_name)

        # Calculates property if there's only one requested.
        if isinstance(properties, str):
            context = _CalculatePropertyContext(node=node, property_name=properties, node_idx=None, column_name=column_name)
            prop = self._resolve_property(context)
            return prop.value

        # Calculates a bunch of properties if many are requested.
        all_properties = list()
        for prop in properties:
            context = _CalculatePropertyContext(node=node, property_name=prop, node_idx=None, column_name=column_name)
            prop = self._resolve_property(context)
            all_properties.append(prop.value)
        return all_properties

    @cache
    def _resolve_property(self, context: _CalculatePropertyContext) -> _Property:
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
        prop = self.invoke_command(context.node, context=context)
        return prop

    def _resolve_property_for_assignname(self, node: nodes.AssignName, context: _CalculatePropertyContext) -> _Property:
        res = self._resolve_property_for_name(node, context)
        return res

    def _resolve_property_for_name(self, node: AstroidName, context: _CalculatePropertyContext) -> _Property:
        trace = self._data_tracer.get_singular_trace(node)

        # Finds the value of the most recent assignment to the requested node.
        timestamp = get_root_timestamp(node)
        last_prop_node = trace.get_properties_at(node, timestamp)
        assert isinstance(last_prop_node, nodes.AssignName), type(last_prop_node)
        assigned_value = self._data_tracer.resolve_to_assigned_value_node(last_prop_node)
        assert isinstance(assigned_value, nodes.NodeNG), type(assigned_value)

        # We need to know what result we're requesting if
        # the method assigns to a tuple.
        node_idx = None
        if isinstance(last_prop_node.parent, nodes.Tuple):
            node_idx = last_prop_node.parent.elts.index(last_prop_node)

        if isinstance(assigned_value, nodes.Call):
            # Calculates the guarantee.
            request = GuaranteeRequest(
                node=assigned_value,
                property_resolver=self,
                property_name=context.property_name,
                output_idx=node_idx,
                target_column=context.column_name,
                config=self._config,
            )
            prop = self._calculate_request(request)
            return prop

        # If we can't calculate it, we continue resolving it.
        # Realistically, this only happens for subscripts.
        new_context = _CalculatePropertyContext(
            node=assigned_value, property_name=context.property_name, node_idx=node_idx, column_name=context.column_name
        )
        prop = self._resolve_property(new_context)
        return prop

    def _resolve_property_for_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        if context.column_name is None:
            # If no column name is specified, some property of the entire dataset
            # is requested (e.g., columns), which must have a corresponding guarantee
            # that we need to calculate.
            prop = self._calculate_from_subscript(node, context)
        else:
            # If a column is specified, the subscript merely acts as an intermediary
            # for which we can continue resolving the property without additional
            # calculations at this point.
            prop = self._resolve_from_subscript(node, context)
        return prop

    def _resolve_from_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        # We construct a trace key using the specified column.
        assert context.column_name is not None, context.column_name
        base_key = self._data_tracer.get_singular_key(node.value)
        df_trace = self._data_tracer.get_trace_with_key(base_key)
        slice_key = format_as_subscript(context.column_name)
        subscript_key = (*base_key, slice_key)

        # We get the traces corresponding to the subscript node.
        subscript_trace_exists = self._data_tracer.trace_exists(subscript_key)
        if not subscript_trace_exists:
            # Question: Is it truly necessary to add these? Wouldn't we just
            # fall back on the base node's trace anyways if it doesn't exist?
            # ---
            # If the trace does't exist, we add one as we need some
            # place to store our properties in the future.
            # Because it does not exist, we know that the specific column
            # was never explictly assigned in the script; hence, the root
            # of the value is the last time that the data frame was assigned.
            assert isinstance(node.value, nodes.Name), type(node.value)
            df_name = self._data_tracer.resolve_to_canonical_name_node(node.value)
            subscript_keys = self._data_tracer.add_trace_with_other_canonical_name(key_node=node, other_node=df_name)
            assert isinstance(subscript_keys, list), type(subscript_keys)
            subscript_traces = [self._data_tracer.get_trace_with_key(key) for key in subscript_keys]
            traces = [df_trace, *subscript_traces]
        else:
            subscript_traces = self._data_tracer.get_trace_with_key(subscript_key)
            assert isinstance(subscript_traces, DataTrace), type(subscript_traces)
            traces = [df_trace, subscript_traces]

        # We select the entire dataset's trace and the subscript's,
        # and collect their properties.
        traces = {trace.get_key(): trace for trace in traces}
        df_trace = traces[base_key]
        df_slice_trace = traces[subscript_key]
        df_props = df_trace.get_properties_at(node)
        assert isinstance(df_props, nodes.NodeNG), type(df_props)
        df_slice_props = df_slice_trace.get_properties_at(node)
        # We select the latest properties based on whether they exist.
        if df_slice_props is None:
            latest_props = df_props
        else:
            # If we have both, we grab the most recent one, as an assignment
            # to the complete dataset will also overwrite the slice.
            t_slice = get_root_timestamp(df_slice_props)
            t_df = get_root_timestamp(df_props)
            latest_props = df_slice_props if t_slice >= t_df else df_props

        # If the properties for this node don't exist (i.e., the specific
        # slice wasn't assigned earlier), we continue resolving the property
        # on the parent object.
        new_context = _CalculatePropertyContext(
            node=latest_props, property_name=context.property_name, node_idx=None, column_name=context.column_name
        )
        prop = self._resolve_property(new_context)

        return prop

    def _calculate_from_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        request = GuaranteeRequest(
            node=node,
            property_resolver=self,
            property_name=context.property_name,
            output_idx=None,
            target_column=None,
            config=self._config,
        )
        prop = self._calculate_request(request)
        return prop

    def _calculate_request(self, request: GuaranteeRequest) -> _Property:
        prop = self._guarantee_calculator.calculate(request)
        prop = _Property(name=request.property_name, value=prop)
        return prop
