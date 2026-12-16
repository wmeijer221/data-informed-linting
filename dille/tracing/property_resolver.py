import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Optional, Tuple, Type, overload

import astroid.nodes as nodes

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.node_timestamp import get_root_timestamp
from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.guarantees.calculator import GuaranteeRequest
from dille.tracing.data_tracer import DataTraceKey, format_as_subscript, parse_subscript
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
_COLUMN_COUNT_NAME = "column_count"
_SHAPE_NAME = "shape"
# The properties of the structure of a frame, which the columns that are added to it change.
_STRUCTURE_PROPERTY_NAMES = (COLUMNS_NAME, _COLUMN_COUNT_NAME, _SHAPE_NAME)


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
        Retrieves several properties of `node` (see `get_property`) for the same column: `column_name`, the first column
        with `with_any_column`, or none for properties of the complete dataset (e.g., `shape`). `prop_types` holds the
        expected type of each property, in the same order.
        """
        column_name = self._resolve_column_name(node, with_any_column, column_name)
        expected_types = prop_types if prop_types is not None else (None,) * len(properties)
        all_properties = tuple(
            self.get_property(node, prop, column_name, prop_type=expected_type)
            for prop, expected_type in zip(properties, expected_types, strict=True)
        )
        return all_properties

    def _resolve_column_name(self, node: nodes.NodeNG, with_any_column: bool, column_name: str | None) -> str | None:
        if with_any_column:
            # We're getting the property with an arbitrary (i.e., the first) column.
            col_context = _CalculatePropertyContext(node=node, property_name=COLUMNS_NAME, node_idx=None, column_name=None)
            columns = self._resolve_property(col_context).value
            columns = check_type(columns, Sequence)
            column_name = check_type(columns[0], str)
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
        latest assignment, unless the requested column is assigned more recently (e.g., `df["a"] = ...`). Its structure
        (`columns`, `column_count` and `shape`) includes the columns that are added to it after that assignment (e.g.,
        `df["new"] = ...`).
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
        if context.column_name is None and context.property_name in _STRUCTURE_PROPERTY_NAMES:
            prop = self._add_new_columns(node, prop, assignment=assignment)
        return prop

    def _add_new_columns(self, node: nodes.Name, prop: _Property, *, assignment: nodes.AssignName) -> _Property:
        """
        Adds the columns that are added to the frame of `node` after `assignment`, its latest complete assignment, and
        before `node` (e.g., `df["new"] = ...`) to `prop`, a property of its structure. pandas appends a new column at the
        end of a frame, and keeps an assigned column that the frame has in its place.
        """
        assigned_columns = self._find_columns_assigned_since(node, assignment=assignment)
        if len(assigned_columns) == 0:
            # No column is assigned to the frame since its latest complete assignment, which gives its structure.
            return prop
        columns_context = _CalculatePropertyContext(node=node, property_name=COLUMNS_NAME, node_idx=None, column_name=None)
        columns = self._resolve_from_assignment(assignment, columns_context).value
        columns = list(check_type(columns, Sequence))
        # The labels are compared as their keys format them, as the labels of the assigned columns come from their keys.
        existing_columns = {format_as_subscript(column) for column in columns}
        new_columns = [column for column in assigned_columns if format_as_subscript(column) not in existing_columns]
        if len(new_columns) == 0:
            # Only columns that the frame has are assigned, which doesn't change its structure.
            return prop
        if prop.name == COLUMNS_NAME:
            value = [*columns, *new_columns]
        elif prop.name == _COLUMN_COUNT_NAME:
            column_count = check_type(prop.value, int)
            value = column_count + len(new_columns)
        else:
            shape = check_type(prop.value, Sequence)
            if len(shape) != 2:
                # Only a frame has columns; the "columns" of a one-dimensional object are its elements (e.g., `s[0] = ...`).
                return prop
            row_count, column_count = shape
            value = (row_count, column_count + len(new_columns))
        new_prop = _Property(name=prop.name, value=value)
        return new_prop

    def _find_columns_assigned_since(self, node: nodes.Name, *, assignment: nodes.AssignName) -> list[str]:
        """
        Finds the labels of the columns that are assigned to the frame of `node` after `assignment` and before `node`, in
        the order in which the data tracer first traced them. The labels come from the keys of the columns' traces (the
        sub-keys of the frame's key), so they are strings (e.g., `"0"` for `df[0] = ...`).
        """
        # TODO: The order of first tracing differs from pandas' order of first assignment when a column is assigned before
        # the frame's latest complete assignment, and added again after another new column.
        # TODO: An assignment to an element of a Series or a row of an array (e.g., `s[0] = ...`) counts as a new column, as
        # the tracer keys it as one (#102).
        frame_key = self._state.data_tracer.get_singular_key(node)
        trace_keys = self._state.data_tracer.get_key(node, include_sub_keys=True)
        trace_keys = check_type(trace_keys, list)
        timestamp = get_root_timestamp(node)
        assigned_columns = list()
        for trace_key in trace_keys:
            if len(trace_key) != len(frame_key) + 1:
                # The key of the frame itself, or of a part of one of its columns (e.g., `df["a"]["b"] = ...`).
                continue
            # The tracer formats every part of a key after the name as a subscript, the columns assigned as attributes
            # included.
            column = check_type(parse_subscript(trace_key[-1]), str)
            column_assignment = self._find_more_recent_column_assignment(
                frame_key, column, assignment=assignment, at=node, timestamp=timestamp
            )
            if column_assignment is None:
                # The column is only assigned before the frame's latest complete assignment, or after `node`.
                continue
            assigned_columns.append(column)
        return assigned_columns

    def _find_latest_assignment(self, node: AstroidName) -> nodes.AssignName:
        """Finds the most recent assignment to the complete value of a name (e.g., `df` in `df = ...`)."""
        trace = self._state.data_tracer.get_singular_trace(node)
        timestamp = get_root_timestamp(node)
        assignment = trace.get_properties_at(node, timestamp)
        assignment = check_type(assignment, nodes.AssignName)
        return assignment

    def _find_more_recent_column_assignment(
        self,
        frame_key: DataTraceKey,
        column_name: str,
        *,
        assignment: nodes.NodeNG,
        at: nodes.NodeNG,
        timestamp: int | None,
    ) -> nodes.Subscript | nodes.AssignAttr | None:
        """
        Finds the target of the latest assignment to a column of a frame before `at` (e.g., `df["a"]` in
        `df["a"] = ...`, or `df.a` in `df.a = ...`), if it is more recent than `assignment`, the latest assignment to the
        complete frame.
        """
        column_key = (*frame_key, format_as_subscript(column_name))
        column_trace_exists = self._state.data_tracer.trace_exists(column_key)
        if not column_trace_exists:
            # The column is never assigned on its own.
            return None
        column_trace = self._state.data_tracer.get_trace_with_key(column_key)
        latest = column_trace.get_properties_at(at, timestamp)
        if latest is None:
            # The column is only assigned after `at` (e.g., when a later call resolves the input of an earlier one).
            return None
        # The trace of a column only holds the targets of the assignments to it, through either syntax.
        latest = check_type(latest, (nodes.Subscript, nodes.AssignAttr))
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
        assigned_value = check_type(assigned_value, nodes.NodeNG)
        node_idx = _get_target_position(assignment)
        prop = self._resolve_from_value(
            assigned_value, property_name=context.property_name, node_idx=node_idx, column_name=context.column_name
        )
        return prop

    def _resolve_from_column_assignment(
        self, target: nodes.Subscript | nodes.AssignAttr, context: _CalculatePropertyContext
    ) -> _Property:
        """
        Resolves a property of a column through the value assigned to it (e.g., `df["a"] = df_a.fillna(0)`): the property
        of the column of that value which ends up in the requested column (see `_find_assigned_column`).
        """
        if context.column_name is None:
            # Callers only resolve a column assignment for a requested column, so this only narrows the type. Column labels
            # need not be strings (e.g., KMeans labels its column `0`), so `check_type(..., str)` would reject valid labels.
            raise TypeError("context.column_name cannot be None.")
        assigned_value = self._state.data_tracer.resolve_to_assigned_value_node(target, follow_names=False)
        assigned_value = check_type(assigned_value, nodes.NodeNG)
        node_idx = _get_target_position(target)
        assigned_column = self._find_assigned_column(
            target, context.column_name, assigned_value=assigned_value, node_idx=node_idx
        )
        prop = self._resolve_from_value(
            assigned_value, property_name=context.property_name, node_idx=node_idx, column_name=assigned_column
        )
        return prop

    def _find_assigned_column(
        self,
        target: nodes.Subscript | nodes.AssignAttr,
        column_name: str,
        *,
        assigned_value: nodes.NodeNG,
        node_idx: int | None,
    ) -> str:
        """
        Finds the label of the column of an assigned value that ends up in `column_name`. pandas assigns columns by position,
        not by label, and the labels of the value often differ from those of the target:

        - `df["a_filled"] = filled_a` assigns a Series labelled `a`;
        - `X[["pc1", "pc2"]] = pca.fit_transform(X)` assigns an array labelled `pca0` and `pca1`;
        - `X[["x1", "x2"]] = X[["x3", "x1"]]` assigns the values of `x3` to `x1`, and those of `x1` to `x2`.

        The position of `column_name` in the target comes from the target's trace keys, which the data tracer builds from
        the labels in the slice, also when the slice is a name (e.g., `df[cols] = ...`).
        """
        # The frame is the subscripted value of a subscript, and the expression of an attribute (e.g., `df` in `df.a`).
        frame = target.value if isinstance(target, nodes.Subscript) else target.expr
        frame_key = self._state.data_tracer.get_singular_key(frame)
        target_keys = self._state.data_tracer.get_key(target)
        target_keys = check_type(target_keys, list)
        position = target_keys.index((*frame_key, format_as_subscript(column_name)))
        value_columns = self._resolve_from_value(
            assigned_value, property_name=COLUMNS_NAME, node_idx=node_idx, column_name=None
        ).value
        value_columns = list(check_type(value_columns, Sequence))
        if len(value_columns) != len(target_keys):
            raise ValueError(
                f"Expected the value assigned to {len(target_keys)} column(s) to have as many columns, "
                f"received {len(value_columns)}."
            )
        assigned_column = value_columns[position]
        return assigned_column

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
        node_idx = check_type(context.node_idx, int)
        source_node = check_type(node.elts[node_idx], nodes.NodeNG)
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
        """
        Resolves a property of a column that is selected from a frame (e.g., `df["a"]`), through the latest assignment to
        the column or to the complete frame, whichever is more recent.
        """
        if context.column_name is None:
            raise TypeError("context.column_name cannot be None.")
        # Only a selection of columns by their labels (e.g., `df[["a", "b"]]`) passes the requested column on to the frame.
        # The data tracer builds no trace keys for other subscripts, such as row filters (e.g., `df[10:20]` or `df[mask]`),
        # so this raises for them, where the frame would give the statistics of all of its rows (#139).
        self._state.data_tracer.get_key(node)
        base_key = self._state.data_tracer.get_singular_key(node.value)
        df_trace = self._state.data_tracer.get_trace_with_key(base_key)
        df_props = df_trace.get_properties_at(node)
        df_props = check_type(df_props, nodes.NodeNG)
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
