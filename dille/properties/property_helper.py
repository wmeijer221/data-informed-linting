import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import astroid.nodes as nodes

from dille.astroid.astroid_command_helper import AstroidCommandHelper
from dille.astroid.name import SUBSCRIPT_NAME_FORMAT, resolve_named_object
from dille.astroid.node_timestamp import get_root_timestamp
from dille.astroid.node_to_string import node_to_string
from dille.astroid.types import AstroidName
from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculator, GuaranteeRequest
from dille.properties.property_container import PropertyContainer
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTrace, DataTracer

logger = logging.getLogger(__name__)


class CalculatePropertyException(DilleException):
    pass


class NoSuchPropertyException(Exception):
    """
    Custom exception type that indicates that the data required to calculate
    a property does not exist (e.g., a trace does not exist). This does not
    specify an issue by itself and is likely related to a problem somewhere
    else (e.g., the function where we should have added the trace).
    """


@dataclass
class CalculatePropertyContext:
    # TODO: This should be frozen, as there is no reason to ever change inner values.
    property_name: str
    node_idx: Optional[int] = None
    column_name: Optional[str] = None

    def __post_init__(self):
        if self.property_name is None or len(self.property_name) == 0:
            raise Exception("Property name cannot be None and must be non-empty.")
        if self.node_idx is not None and self.node_idx < 0:
            raise Exception("If node_idx is not None, it must be greater or equal to zero.")

    @staticmethod
    def from_context(
        context: "CalculatePropertyContext", node_idx: Optional[int] = None, column_name: Optional[str] = None
    ) -> "CalculatePropertyContext":
        node_idx = context.node_idx if node_idx is None else node_idx
        column_name = context.column_name if column_name is None else column_name
        return CalculatePropertyContext(context.property_name, node_idx=node_idx, column_name=column_name)


# TODO: We should rewrite this class to become dependent on the pipeline extracter rather than the data tracer.
# It's a simpler and more intuitive interface.


class PropertyHelper:
    def __init__(
        self,
        data_tracer: DataTracer,
        call_tracer: CallTracer,
        guarantee_calculator: GuaranteeCalculator,
        config: DatasetApiConflictCheckerConfig,
    ):
        # TODO: It would be great if we could make this independent of the `DataTracer`
        # and use the `PipelineExtracter` instead.
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._guarantee_calculator = guarantee_calculator
        self._calculate_property_for = AstroidCommandHelper(invoker=self, command_prefix="_calculate_property_for_")
        self._resolve_property_for = AstroidCommandHelper(invoker=self, command_prefix="_resolve_property_for_")
        self._config = config

    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: str | Sequence[str],
        column_name: Optional[str] = None,
        suppress_exception: bool = False,
    ) -> Any | Sequence[Any]:
        """
        Implements the main logic to retrieve properties through the control/data flow.
        The `node` is the object for which the properties are retrieved, `properties` specifies
        what single/multiple properties you want to retrieve, `column_name` for which feature
        in the dataset you want to retrieve the property (if None, we pick the first feature of
        the dataset), and `suppress_exception` allows you to ignore any errors, and just retrieve,
        `None` instead when the retrieval process fails.
        """
        # TODO: Add support for node_idx as an argument?

        def _get_property(context: CalculatePropertyContext):
            """Helper method to standardize the try-except template."""
            try:
                # TODO: Merge this with `PropertyHelper._resolve_property`; it's duplicate code.
                columns = self._resolve_property_for(node, context=context)
            except (NoSuchPropertyException, DilleNotImplementedError) as ex:
                if suppress_exception:
                    logger.error(("Property calculation raised an exception", context, node, ex))
                    return None
                else:
                    raise CalculatePropertyException("Property calculation raised an exception", node, context) from ex
            return columns

        if not isinstance(properties, str) and any(prop == "columns" for prop in properties):
            raise ValueError("The 'columns' property must be specified as a string, " "not as an element of a sequence.")

        if column_name is None and properties != "columns":
            # We're getting the property with an arbitrary column.
            col_context = CalculatePropertyContext("columns", column_name=None)
            columns = _get_property(col_context)
            if not isinstance(columns, Sequence):
                raise ValueError("Columns must be a Sequence")
            column_name = columns[0]

        # Calculated the actual property
        if isinstance(properties, str):
            # Singleton property
            context = CalculatePropertyContext(properties, column_name=column_name)
            property = _get_property(context)
            return property
        else:
            # List of properties
            all_properties = [None] * len(properties)
            for i, name in enumerate(properties):
                context = CalculatePropertyContext(name, column_name=column_name)
                property = _get_property(context)
                all_properties[i] = property
            return all_properties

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
            prop = self._resolve_property_for(node, context=context)
        except Exception as ex:
            raise CalculatePropertyException("Resolve property raised an exception", node, context) from ex
        return prop

    def _resolve_property_for_name(self, name_node: AstroidName, context: CalculatePropertyContext) -> Any:
        trace = self._data_tracer.get_trace_as_datatrace(name_node)
        # NOTE: We use the root's lineno, as multiline statements like `a = \n f(a)`
        # would otherwise return the same assignment, causing a recursive loop. The
        # root statement would have a lower lineno than the name node.
        properties = _resolve_name(trace, name_node)
        if properties is None:
            raise NoSuchPropertyException(f"Could not find properties for node {node_to_string(name_node)}", context)
        prop_key = (context.column_name, context.node_idx, context.property_name)
        if prop_key in properties:
            # Gets cached properties
            prop = properties[prop_key]
        else:
            # Calculates the properties and caches them.
            prop = self._calculate_property(name_node, trace, context)
            properties[prop_key] = prop
        return prop

    def _resolve_property_for_assignname(self, name_node: nodes.AssignName, context: CalculatePropertyContext) -> Any:
        res = self._resolve_property_for_name(name_node, context)
        return res

    def _resolve_property_for_subscript(self, subscript_node: nodes.Subscript, context: CalculatePropertyContext) -> Any:
        if not isinstance(subscript_node.slice, (nodes.Const, nodes.List, AstroidName)):
            # TODO: Implement this.
            raise DilleNotImplementedError("Cannot resolve subscript for slice type", subscript_node.slice)

        trace = self._data_tracer.get_trace(subscript_node)
        if trace is None:
            raise NoSuchPropertyException("Could not find trace for node", subscript_node, context)

        # Finds the trace that's relevant to this node.
        if isinstance(trace, Mapping):
            if context.column_name is None:
                raise DilleException("context.column_name cannot be None when trace is Mapping")
            if not isinstance(subscript_node, nodes.Subscript):
                raise DilleException(f"Expected astroid.nodes.Subscript, got {type(subscript_node)}")
            base_key = resolve_named_object(subscript_node.value)
            key = SUBSCRIPT_NAME_FORMAT.format(context.column_name)
            key = (*base_key, key)
            if key not in trace:
                raise NoSuchPropertyException("Could not find trace for node", subscript_node, context)
            trace = trace[key]

        properties = _resolve_name(trace, subscript_node)
        if properties is None:
            # If it doesn't have properties, it's parent object might.
            parent = subscript_node.value
            if not isinstance(parent, AstroidName):
                raise DilleNotImplementedError(f"Expected object of type `AstroidName`, not {type(parent)}.")
            if context.column_name is None and not isinstance(subscript_node.slice, nodes.Const):
                raise DilleNotImplementedError(
                    f"Expected object of type `nodes.Const` when no column name is specified, not {type(subscript_node.slice)}"
                )
            if context.column_name is None:
                context.column_name = subscript_node.slice.value
            prop = self._resolve_property(parent, context)
        else:
            # If it has its own properties, we either get them from
            # cache, or we calculate them.
            prop_key = (context.column_name, context.node_idx, context.property_name)
            if prop_key in properties:
                prop = properties[prop_key]
            else:
                prop = self._calculate_property(subscript_node, trace, context)
                properties[prop_key] = prop
        return prop

    def _calculate_property(self, node: nodes.NodeNG, trace: DataTrace, context: CalculatePropertyContext):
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
        last_prop = _resolve_name(trace, node)
        if last_prop is None:
            raise NoSuchPropertyException(f"Could not find properties for node {node_to_string(node)}")
        assign_node = last_prop._node.parent
        node_idx = None
        if isinstance(assign_node, nodes.Tuple):
            node_idx = assign_node.elts.index(last_prop._node)
            assign_node = assign_node.parent
        if not isinstance(assign_node, (nodes.Assign, nodes.AssignName, nodes.AssignAttr)):
            raise DilleNotImplementedError("Node is not an assignment", node)

        # Finds source call
        inner_context = CalculatePropertyContext.from_context(context, node_idx=node_idx)
        prop = self._calculate_property_for(assign_node.value, context=inner_context)
        return prop

    def _calculate_property_for_call(self, call_node: nodes.Call, context: CalculatePropertyContext) -> Any:
        request = GuaranteeRequest(
            call_node=call_node,
            property_helper=self,
            property_name=context.property_name,
            output_idx=context.node_idx,
            target_column=context.column_name,
            config=self._config,
        )
        prop = self._guarantee_calculator.calculate(request)
        return prop

    def _calculate_property_for_subscript(self, subscript_node: nodes.Subscript, context: CalculatePropertyContext) -> Any:
        if not isinstance(subscript_node.slice, (nodes.Const, nodes.List, AstroidName)):
            raise DilleNotImplementedError(
                f"Expected slice of type [`List`, `Const`, `Name`], not {type(subscript_node.slice)}"
            )

        if isinstance(subscript_node.slice, AstroidName):
            # Figures out what type of slice we're working with.
            slice_ = self._data_tracer.resolve_to_assigned_value_node(subscript_node.slice)
            if not isinstance(slice_, (nodes.Const, nodes.List)):
                raise NotImplementedError(f"Expected `Const` or `List`, received {type(slice_)}")
        else:
            slice_ = subscript_node.slice

        # Resolves the slice.
        if isinstance(slice_, nodes.List) and context.column_name is not None:
            if not all(isinstance(ele, nodes.Const) for ele in slice_.elts):
                raise DilleNotImplementedError("Slice element is not Const", slice_)
            if all(context.column_name != ele.value for ele in slice_.elts):
                raise DilleException("Specified column is not present in slice.")
            column = context.column_name
        elif isinstance(slice_, nodes.List) and context.column_name is None and len(slice_.elts) == 1:
            column = slice_.elts[0]
            if not isinstance(column, nodes.Const):
                raise DilleNotImplementedError("Singleton slice element is not a Const", slice_)
            column = column.value
        elif isinstance(slice_, nodes.Const):
            column = slice_.value
        elif context.column_name is None and isinstance(slice_, nodes.List):
            if any(not isinstance(ele, nodes.Const) for ele in slice_.elts):
                raise DilleException("Combined slice elements must be Const")
            # TODO: I'm not sure if adding edge-cases like is the right thing to do.
            # Limiting it to columns is probably alright as that's intrinsic to the astroid object.
            if context.property_name == "columns":
                columns = [ele.value for ele in slice_.elts]
                return columns
            elif context.property_name == "column_count":
                column_count = len(slice_.elts)
                return column_count
            raise DilleNotImplementedError(
                "No support when slice is astroid.nodes.List without specified column_name", subscript_node, context
            )
        else:
            raise DilleNotImplementedError("Cannot resolve unsupported slice type", slice_)

        base_key = resolve_named_object(subscript_node.value)
        col_key = SUBSCRIPT_NAME_FORMAT.format(column)
        col_key = (*base_key, col_key)
        trace = self._data_tracer.get_trace_from_key(col_key)
        if trace is None:
            # Fallback behaviour when the column was not explicitly assigned.
            trace = self._data_tracer.get_trace_from_key(base_key)
        if trace is None:
            raise NoSuchPropertyException("Could not find trace for node", subscript_node, context)
        inner_context = CalculatePropertyContext.from_context(context, column_name=column)
        # HACK: We resolve the property from the subscript node. This is a bit of a hack, but it works for now.
        prop = self._resolve_property(subscript_node, inner_context)
        return prop

    def _calculate_property_for_name(self, name_node: AstroidName, context: CalculatePropertyContext) -> Any:
        # This happens with statements like `var_a = var_b`
        # We essentially just forward the request, but use the other name.
        new_context = CalculatePropertyContext.from_context(context=context)
        prop = self._resolve_property(name_node, new_context)
        return prop

    def _calculate_property_for_assignname(self, name_node: nodes.AssignName, context: CalculatePropertyContext) -> Any:
        prop = self._calculate_property_for_name(name_node, context)
        return prop


def _resolve_name(trace: DataTrace, node: nodes.NodeNG) -> PropertyContainer | None:
    """
    Helper method to retrieve the name object for the name that's being resolved.
    """

    # We use the root's lineno, as multiline statements like `a = \n f(a)`
    # would otherwise return the same assignment, causing a recursive loop. The
    # root statement would have a lower lineno than the name node.
    timestamp = get_root_timestamp(node)
    properties = trace.get_properties_at(node, timestamp=timestamp)
    return properties
