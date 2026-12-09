import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Optional, Tuple, Type, overload

import astroid.nodes as nodes
from astroid.const import Context

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.node_timestamp import get_root_timestamp
from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.guarantees.calculator import GuaranteeRequest
from dille.tracing.data_tracer import DataTraceKey, format_as_subscript
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)


class PropertyResolverError(DilleAstroidNodeException):
    """Exception that's raise when property resolution failed."""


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
    def __init__(self, state: CheckerState):
        self._state = state
        super().__init__(invoker=self, command_prefix="_resolve_property_for_")

    @overload
    def get_property(
        self, node: nodes.NodeNG, property: str, column_name: Optional[str] = None, *, with_any_column: bool = False
    ) -> Any: ...

    @overload
    def get_property[T](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: Type[T],
        with_any_column: bool = False,
    ) -> T: ...

    @overload
    def get_property[T1, T2](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: tuple[Type[T1], Type[T2]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2]: ...

    @overload
    def get_property[T1, T2, T3](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: tuple[Type[T1], Type[T2], Type[T3]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2, T3]: ...

    @overload
    def get_property[T1, T2, T3, T4](
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: tuple[Type[T1], Type[T2], Type[T3], Type[T4]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2, T3, T4]: ...

    @overload
    def get_property(
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: Optional[Type | tuple[Type, ...]] = None,
        with_any_column: bool = False,
    ) -> Any | tuple[Any]: ...

    def get_property(
        self,
        node: nodes.NodeNG,
        property: str,
        column_name: Optional[str] = None,
        *,
        prop_type: Optional[Type | tuple[Type, ...]] = None,
        with_any_column: bool = False,
    ) -> Any | tuple[Any]:
        column_name = self._resolve_column_name(node, with_any_column, column_name)
        context = _CalculatePropertyContext(node=node, property_name=property, node_idx=None, column_name=column_name)
        prop = self._resolve_property(context)
        prop_value = prop.value
        if prop_type is not None:
            prop_value = check_type(prop_value, prop_type)
        return prop_value

    @overload
    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        with_any_column: bool = False,
    ) -> tuple[Any, ...]: ...

    @overload
    def get_properties[T1, T2](
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: tuple[Type[T1], Type[T2]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2]: ...

    @overload
    def get_properties[T1, T2, T3](
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: tuple[Type[T1], Type[T2], Type[T3]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2, T3]: ...

    @overload
    def get_properties[T1, T2, T3, T4](
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: tuple[Type[T1], Type[T2], Type[T3], Type[T4]],
        with_any_column: bool = False,
    ) -> tuple[T1, T2, T3, T4]: ...

    @raise_as(PropertyResolverError)
    def get_properties(
        self,
        node: nodes.NodeNG,
        properties: Sequence[str],
        column_name: Optional[str] = None,
        *,
        prop_types: Optional[tuple[Type, ...]] = None,
        with_any_column: bool = False,
    ) -> tuple[Any, ...]:
        """
        Implements the main logic to retrieve properties through the control/data flow.
        The `node` is the object for which the properties are retrieved, `properties` specifies
        what single/multiple properties you want to retrieve, `column_name` for which feature
        in the dataset you want to retrieve the property (if None, we pick the first feature of
        the dataset), and `suppress_exception` allows you to ignore any errors, and just retrieve,
        `None` instead when the retrieval process fails.
        """

        if isinstance(properties, str):
            return self.get_property(
                node=node,
                property=properties,
                column_name=column_name,
                with_any_column=with_any_column,
            )
        column_name = self._resolve_column_name(node, with_any_column, column_name)
        all_properties = list()
        for prop in properties:
            context = _CalculatePropertyContext(node=node, property_name=prop, node_idx=None, column_name=column_name)
            prop = self._resolve_property(context)
            all_properties.append(prop.value)
        if prop_types is not None:
            for value, expected_type in zip(all_properties, prop_types, strict=True):
                check_type(value, expected_type)
        return tuple(all_properties)

    def _resolve_column_name(self, node: nodes.NodeNG, with_any_column: bool, column_name: str | None) -> str | None:
        if with_any_column:
            # We're getting the property with an arbitrary (i.e., the first) column.
            col_context = _CalculatePropertyContext(node=node, property_name=COLUMNS_NAME, node_idx=None, column_name=None)
            columns = self._resolve_property(col_context)
            if columns.value is None:
                raise TypeError("columns.value cannot be None.")
            if not isinstance(columns.value, Sequence):
                raise TypeError(f"Expected Sequence for columns.value, received {type(columns.value)}")
            column_name = columns.value[0]
            if not isinstance(column_name, str):
                raise TypeError("column_name must be string, not", type(column_name))
            return column_name
        else:
            # NOTE: If a dataframe property is requested (e.g., the shape), the column name
            # can be none. If a column-name-dependent property is requested, the request will
            # crash eventually, so there's no need to check the value here.
            # if column_name is None:
            # raise TypeError('column_name cannot be None if with_any_column is False.')
            return column_name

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
        """Resolves a property of a name as it is assigned (e.g., `df` in `df = pandas.read_csv(path)`)."""
        assignment = self._find_latest_assignment(node)
        prop = self._resolve_from_assignment(assignment, context)
        return prop

    def _resolve_property_for_name(self, node: nodes.Name, context: _CalculatePropertyContext) -> _Property:
        """
        Resolves a property of a name where it is used (e.g., `df` in `X = df.drop(columns=c)`), which is the value of its
        latest assignment, unless the requested column is assigned more recently (e.g., `df["a"] = ...`).
        """
        assignment = self._find_latest_assignment(node)
        if context.column_name is not None:
            frame_key = self._state.data_tracer.get_singular_key(node)
            column_assignment = self._find_more_recent_column_assignment(
                frame_key, context.column_name, assignment=assignment, at=node, timestamp=get_root_timestamp(node)
            )
            if column_assignment is not None:
                prop = self._resolve_from_column_assignment(column_assignment, context)
                return prop
        prop = self._resolve_from_assignment(assignment, context)
        return prop

    def _find_latest_assignment(self, node: AstroidName) -> nodes.AssignName:
        """Finds the most recent assignment to the complete value of a name (e.g., `df` in `df = ...`)."""
        trace = self._state.data_tracer.get_singular_trace(node)
        timestamp = get_root_timestamp(node)
        assignment = trace.get_properties_at(node, timestamp)
        if assignment is None:
            raise TypeError("assignment cannot be None.")
        if not isinstance(assignment, nodes.AssignName):
            raise TypeError(f"Expected nodes.AssignName for assignment, received {type(assignment)}")
        return assignment

    def _find_more_recent_column_assignment(
        self,
        frame_key: DataTraceKey,
        column_name: str,
        *,
        assignment: nodes.NodeNG,
        at: nodes.NodeNG,
        timestamp: int | None,
    ) -> nodes.Subscript | None:
        """
        Finds the target of the latest assignment to a column of a frame before `at` (e.g., `df["a"]` in
        `df["a"] = ...`), if it is more recent than `assignment`, the latest assignment to the complete frame.
        """
        column_key = (*frame_key, format_as_subscript(column_name))
        column_trace_exists = self._state.data_tracer.trace_exists(column_key)
        if not column_trace_exists:
            # The column is never assigned on its own.
            return None
        column_trace = self._state.data_tracer.get_trace_with_key(column_key)
        latest = column_trace.get_properties_at(at, timestamp, warn_if_missing=False)
        is_column_assignment = isinstance(latest, nodes.Subscript) and latest.ctx == Context.Store
        if not is_column_assignment:
            # Either the column is not assigned before `at`, or its trace only holds the assignment of the complete
            # frame, which reading the column adds (see `_resolve_from_subscript`).
            return None
        is_more_recent = get_root_timestamp(latest) > get_root_timestamp(assignment)
        if not is_more_recent:
            # Assigning the complete frame replaces the column as well.
            return None
        return latest

    def _resolve_from_assignment(self, assignment: nodes.AssignName, context: _CalculatePropertyContext) -> _Property:
        """
        Resolves a property through the value assigned to a name. An alias (e.g., `b = a`) is resolved as a use of the name
        it aliases at the alias, so that the column assignments to that name before the alias are taken into account.
        """
        assigned_value = self._state.data_tracer.resolve_to_assigned_value_node(assignment, follow_names=False)
        if assigned_value is None:
            raise TypeError("assigned_value cannot be None.")
        if not isinstance(assigned_value, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for assigned_value, received {type(assigned_value)}")
        node_idx = _get_target_position(assignment)
        prop = self._resolve_from_value(
            assigned_value, property_name=context.property_name, node_idx=node_idx, column_name=context.column_name
        )
        return prop

    def _resolve_from_column_assignment(self, target: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        """
        Resolves a property of a column through the value assigned to it (e.g., `df["a"] = df_a.fillna(0)`). pandas assigns
        columns by position (`df[["a", "b"]] = other` assigns the first column of `other` to `a`), so the property is
        resolved for the column at the same position in the assigned value.
        """
        if context.column_name is None:
            raise TypeError("context.column_name cannot be None.")
        assigned_value = self._state.data_tracer.resolve_to_assigned_value_node(target, follow_names=False)
        if not isinstance(assigned_value, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for assigned_value, received {type(assigned_value)}")
        node_idx = _get_target_position(target)

        frame_key = self._state.data_tracer.get_singular_key(target.value)
        column_key = (*frame_key, format_as_subscript(context.column_name))
        target_keys = self._state.data_tracer.get_key(target)
        target_keys = check_type(target_keys, list)
        position = target_keys.index(column_key)
        value_columns = self._resolve_from_value(
            assigned_value, property_name=COLUMNS_NAME, node_idx=node_idx, column_name=None
        ).value
        value_columns = list(check_type(value_columns, Sequence))
        if len(value_columns) != len(target_keys):
            raise ValueError(
                f"Expected the value assigned to {len(target_keys)} column(s) to have as many columns, "
                f"received {len(value_columns)}."
            )

        source_column = value_columns[position]
        prop = self._resolve_from_value(
            assigned_value, property_name=context.property_name, node_idx=node_idx, column_name=source_column
        )
        return prop

    def _resolve_from_value(
        self, value: nodes.NodeNG, *, property_name: str, node_idx: int | None, column_name: str | None
    ) -> _Property:
        """Resolves a property of an assigned value (e.g., `pandas.read_csv(path)` in `df = pandas.read_csv(path)`)."""
        if isinstance(value, nodes.Call):
            # Calculates the guarantee.
            request = GuaranteeRequest(
                state=self._state,
                node=value,
                property_name=property_name,
                output_idx=node_idx,
                target_column=column_name,
            )
            prop = self._calculate_request(request)
            return prop

        # If we can't calculate it, we continue resolving it (e.g., for a subscript, or for the name of an alias).
        new_context = _CalculatePropertyContext(
            node=value, property_name=property_name, node_idx=node_idx, column_name=column_name
        )
        prop = self._resolve_property(new_context)
        return prop

    def _resolve_property_for_list(self, node: nodes.List, context: _CalculatePropertyContext) -> _Property:
        prop = self._resolve_property_for_tuple(node, context)
        return prop

    def _resolve_property_for_tuple(self, node: nodes.Tuple | nodes.List, context: _CalculatePropertyContext) -> _Property:
        if context.node_idx is None:
            raise TypeError("context.node_idx cannot be None.")
        if not isinstance(context.node_idx, int):
            raise TypeError(f"Expected int for context.node_idx, received {type(context.node_idx)}")
        source_node = node.elts[context.node_idx]
        if not isinstance(source_node, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for source_node, received {type(source_node)}")
        new_context = _CalculatePropertyContext(
            node=source_node, property_name=context.property_name, node_idx=None, column_name=context.column_name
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
        if context.column_name is None:
            raise TypeError("context.column_name cannot be None.")
        base_key = self._state.data_tracer.get_singular_key(node.value)
        df_trace = self._state.data_tracer.get_trace_with_key(base_key)
        slice_key = format_as_subscript(context.column_name)
        subscript_key = (*base_key, slice_key)

        # We get the traces corresponding to the subscript node.
        subscript_trace_exists = self._state.data_tracer.trace_exists(subscript_key)
        if not subscript_trace_exists:
            # Question: Is it truly necessary to add these? Wouldn't we just
            # fall back on the base node's trace anyways if it doesn't exist?
            # ---
            # If the trace does't exist, we add one as we need some
            # place to store our properties in the future.
            # Because it does not exist, we know that the specific column
            # was never explictly assigned in the script; hence, the root
            # of the value is the last time that the data frame was assigned.
            if not isinstance(node.value, nodes.Name):
                raise TypeError(f"Expected nodes.Name for node.value, received {type(node.value)}")
            df_name = self._state.data_tracer.resolve_to_canonical_name_node(node.value)
            self._state.data_tracer.add_trace_with_other_canonical_name(key_node=node, other_node=df_name)

        df_props = df_trace.get_properties_at(node)
        if df_props is None:
            raise TypeError("df_props cannot be None.")
        if not isinstance(df_props, nodes.NodeNG):
            raise TypeError(f"Expected nodes.NodeNG for df_props, received {type(df_props)}")
        # If the column is assigned more recently than the entire dataset, its property follows from the assigned value;
        # an assignment to the entire dataset overwrites the column as well.
        column_assignment = self._find_more_recent_column_assignment(
            base_key, context.column_name, assignment=df_props, at=node, timestamp=None
        )
        if column_assignment is not None:
            prop = self._resolve_from_column_assignment(column_assignment, context)
            return prop

        # Otherwise (i.e., the specific column wasn't assigned more recently), we continue resolving the property on the
        # parent object.
        new_context = _CalculatePropertyContext(
            node=df_props, property_name=context.property_name, node_idx=None, column_name=context.column_name
        )
        prop = self._resolve_property(new_context)

        return prop

    def _calculate_from_subscript(self, node: nodes.Subscript, context: _CalculatePropertyContext) -> _Property:
        request = GuaranteeRequest(
            state=self._state,
            node=node,
            property_name=context.property_name,
            output_idx=None,
            target_column=None,
        )
        prop = self._calculate_request(request)
        return prop

    def _calculate_request(self, request: GuaranteeRequest) -> _Property:
        prop = self._state.guarantee_calculator.calculate(request)
        prop = _Property(name=request.property_name, value=prop)
        return prop


def _get_target_position(target: nodes.NodeNG) -> int | None:
    """Returns the position of an assignment target in a tuple target (e.g., `b` in `a, b = ...`), if it is part of one."""
    if not isinstance(target.parent, nodes.Tuple | nodes.List):
        # The target is assigned the complete value.
        return None
    position = target.parent.elts.index(target)
    return position
