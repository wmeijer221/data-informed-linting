import logging
from dataclasses import dataclass
from typing import Any, Tuple, TypeAlias, overload

import astroid.nodes as nodes
from astroid.const import Context

from dille.astroid_tools.astroid_command_helper import AstroidCommandHelper
from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.astroid_tools.types import AstroidName, NameLike
from dille.exceptions.decorator import raise_as
from dille.exceptions.dille_exception import DilleException
from dille.tracing.data_trace import DataTrace
from dille.util.check_type import check_type

logger = logging.getLogger(__name__)

_SUBSCRIPT_NAME_FORMAT = "[{}]"


DataTraceKey: TypeAlias = Tuple[str, ...]


class DataTraceException(DilleAstroidNodeException):
    """Raised when data tracing fails."""


@dataclass(frozen=True, kw_only=True)
class _DataTraceKey:
    """
    Data object containing the generated key,
    and the node on which it was based.
    """

    key: Tuple[str, ...]
    node: nodes.NodeNG

    def __hash__(self) -> int:
        return hash(self.key)


class DataTracer:
    """Data container for storing named objects: names, dicts, etc."""

    # TODO: A Series is only recognized syntactically, as a single-label subscript such as `df["a"]`, so Series
    # obtained otherwise (e.g., `df.a`) are treated as frames (#102).

    def __init__(self):
        self._data: dict[DataTraceKey, DataTrace] = dict()
        self._key_resolver = _DataTracerKeyResolver(data_tracer=self)

    @raise_as(DataTraceException)
    def get_singular_key(self, node: nodes.NodeNG, *, attribute_is_column: bool = False) -> DataTraceKey:
        """Returns the one key of `node` (see `get_key`), and raises when `node` has several (e.g., `df[["a", "b"]]`)."""
        trace_key = self.get_key(node, include_sub_keys=False, attribute_is_column=attribute_is_column)
        if isinstance(trace_key, list):
            if len(trace_key) != 1:
                raise ValueError(f"Expected exactly one trace key, received {len(trace_key)}.")
            return trace_key[0]
        else:
            return trace_key

    @raise_as(DataTraceException)
    def get_key(
        self, node: nodes.NodeNG, *, include_sub_keys: bool = False, attribute_is_column: bool = False
    ) -> DataTraceKey | list[DataTraceKey]:
        """
        Returns the key of the trace of `node`, or a key for each object that `node` refers to (e.g., `df[["a", "b"]]` or a
        tuple target). With `include_sub_keys`, the keys of the traced sub-objects follow (e.g., `("df", "[a]")` for `df`).

        `attribute_is_column` states that `node`, an attribute, is a column of its expression. It then gets the key of the
        subscript of that column: `df.a` and `df["a"]` both get `[("df", "[a]")]`, so that a column that is written
        through one syntax and read through the other has one trace. The tracer doesn't decide this itself: pandas checks
        the attributes of `DataFrame` before the columns of the frame, so it takes the frame's columns at `node` (#182).
        An attribute that isn't a column has no key, and raises. The flag only concerns `node` itself: it is ignored for
        other nodes, including the attributes in a tuple target and in the expression of `node` (e.g., `df.a` in
        `df.a.b`).
        """
        trace_keys = self._get_key(node, attribute_is_column=attribute_is_column)
        trace_keys = self._parse_key_to_public_interface(trace_keys)
        if include_sub_keys:
            if not isinstance(trace_keys, list):
                trace_keys = [trace_keys]
            sub_keys = self._get_sub_keys(trace_keys)
            trace_keys.extend(sub_keys)
        return trace_keys

    @raise_as(DataTraceException)
    def add_trace(self, node: nodes.NodeNG, *, attribute_is_column: bool = False) -> DataTraceKey | list[DataTraceKey]:
        """
        Traces an assignment to `node`, an assignment target, under its key (see `get_key`), and returns that key. With
        `attribute_is_column`, an assignment to an attribute (e.g., `df.a = ...`) is traced as one to the column.
        """
        # The node must be assignable (on the left-hand side of an assignment,
        # such as `x = ...`).
        if not isinstance(node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript | nodes.Tuple | nodes.List):
            raise TypeError("Expected an assignment target, received " f"{type(node)}.")
        if isinstance(node, nodes.Tuple) and node.ctx != Context.Store:
            raise ValueError(f"Expected assignment context, received {node.ctx}.")
        if isinstance(node, nodes.Subscript) and node.ctx != Context.Store:
            raise ValueError(f"Expected assignment context, received {node.ctx}.")
        if isinstance(node, nodes.List) and node.ctx != Context.Store:
            raise ValueError(f"Expected assignment context, received {node.ctx}.")

        trace_keys = self._get_key(node, attribute_is_column=attribute_is_column)
        if isinstance(trace_keys, list):
            for ele in trace_keys:
                if not isinstance(ele.node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript):
                    raise TypeError("Expected an assignment target for ele.node, received " f"{type(ele.node)}.")
                if isinstance(ele.node, nodes.Subscript) and ele.node.ctx != Context.Store:
                    raise ValueError(f"Expected assignment context, received {ele.node.ctx}.")
                self._add_trace_with_key(ele, ele.node)
        else:
            if not isinstance(trace_keys.node, nodes.AssignName | nodes.AssignAttr | nodes.Subscript):
                raise TypeError("Expected an assignment target for trace_keys.node, received " f"{type(trace_keys.node)}.")
            if isinstance(trace_keys.node, nodes.Subscript) and trace_keys.node.ctx != Context.Store:
                raise ValueError(f"Expected assignment context, received {trace_keys.node.ctx}.")
            self._add_trace_with_key(trace_keys, trace_keys.node)
        trace_keys = self._parse_key_to_public_interface(trace_keys)
        return trace_keys

    def _get_key(self, node: nodes.NodeNG, *, attribute_is_column: bool) -> _DataTraceKey | list[_DataTraceKey]:
        trace_keys = self._key_resolver.build_key_from(node, attribute_is_column=attribute_is_column)
        return trace_keys

    def _get_sub_keys(self, trace_keys: list[DataTraceKey]) -> list[DataTraceKey]:
        sub_keys = [
            sub_key
            for sub_key in self._data.keys()
            for key in trace_keys
            if len(key) <= len(sub_key) and sub_key[: len(key)] == key and sub_key != key
        ]
        return sub_keys

    def _parse_key_to_public_interface(
        self, trace_keys: _DataTraceKey | list[_DataTraceKey]
    ) -> DataTraceKey | list[DataTraceKey]:
        if isinstance(trace_keys, list):
            trace_keys_ = [ele.key for ele in trace_keys]
        else:
            trace_keys_ = trace_keys.key
        return trace_keys_

    @raise_as(DataTraceException)
    def get_trace(self, node: nodes.NodeNG) -> DataTrace | list[DataTrace]:
        trace_key = self.get_key(node)
        if isinstance(trace_key, list):
            all_traces = list()
            for ele in trace_key:
                trace = self.get_trace_with_key(ele)
                all_traces.append(trace)
            return all_traces
        else:
            trace = self.get_trace_with_key(trace_key)
            return trace

    @raise_as(DataTraceException)
    def get_singular_trace(self, node: nodes.NodeNG) -> DataTrace:
        """
        Helper method that can be used when you're sure you
        won't retrieve a dictionary as a DataTrace.
        """
        trace = self.get_trace(node)
        if isinstance(trace, DataTrace):
            return trace
        else:
            if len(trace) != 1:
                raise ValueError(f"Expected exactly one trace, received {len(trace)}.")
            trace = trace[0]
            return trace

    @raise_as(DataTraceException)
    def resolve_to_assigned_value_node(self, name: NameLike, *, follow_names: bool = True) -> nodes.NodeNG | None:
        """
        Retrieves the assigned value of the passed name node.
        If this node was previously assigned to by a name, it
        recursively continues resolving for that name until a
        non-name value is reached. This value node is then
        returned. With `follow_names` disabled, it returns the
        directly assigned value instead, which can be a name.
        """
        assign = self._resolve_name(name)
        value = assign.value
        if follow_names and isinstance(value, AstroidName):
            # Recursively resolves the name until an actual value is reached.
            value = self.resolve_to_assigned_value_node(value)
        return value

    @raise_as(DataTraceException)
    def resolve_to_canonical_name_node(self, name_node: AstroidName) -> nodes.AssignName:
        """
        Retrieves the `AssignName` node that, representing the same
        object as the passed name node, in the position where it was
        most recently assigned to with a non-Name value. This method
        is very similar to `resolve_to_assigned_value_node`, but
        returns the assigned name rather than the assigned value.
        Aliases are followed, including the elements of a tuple alias
        (e.g., `a` in `a, b = x, y` resolves through `x`); a name that
        a value is unpacked into (e.g., `a` in `a, b = pair`) is not an
        alias, and is its own canonical name.
        """

        def __find_name_in_assigned_targets(assigned_node: nodes.NodeNG) -> nodes.AssignName | None:
            if isinstance(assigned_node, nodes.AssignName) and name_node.name == assigned_node.name:
                return assigned_node
            elif isinstance(assigned_node, nodes.Tuple):
                for ele in assigned_node.elts:
                    if isinstance(ele, nodes.AssignName) and name_node.name == ele.name:
                        return ele
            # Another target of a chained assignment (e.g., `b` in `d["a"] = b = foo()`) may hold the name.
            return None

        assign = self._resolve_name(name_node)
        aliased_name = _get_aliased_name(assign, name_node)
        if aliased_name is not None:
            # Recursively resolves the name until the root value is found.
            root_name = self.resolve_to_canonical_name_node(aliased_name)
            return root_name

        # Searches for it in the targets of the assignment.
        targets = [assign.target] if isinstance(assign, nodes.AnnAssign) else assign.targets
        for assign_name in targets:
            root_name = __find_name_in_assigned_targets(assign_name)
            if root_name is not None:
                return root_name

        raise DilleException(f"Could not find assigned target name {name_node}")

    def _add_trace_with_key(self, key: _DataTraceKey, node: nodes.NodeNG):
        if not self.trace_exists(key.key):
            new_trace = DataTrace(key.key, node)
            self._data[key.key] = new_trace
        self._data[key.key].add_timestamp(node)

    @raise_as(DataTraceException)
    def get_trace_with_key(self, key: DataTraceKey) -> DataTrace:
        if not self.trace_exists(key):
            raise KeyError(key)
        trace = self._data[key]
        return trace

    @overload
    def trace_exists(self, key: DataTraceKey) -> bool:
        """
        Method that tests whether the specified DataTraceKey exists among
        the traces.
        """
        ...

    @overload
    def trace_exists(self, key: nodes.NodeNG) -> bool:
        """
        Helper method that first extracts the key corresponding to the node,
        and then tests if the key exists in the data traces.
        """
        ...

    @raise_as(DataTraceException)
    def trace_exists(self, key: DataTraceKey | nodes.NodeNG) -> bool:
        if isinstance(key, nodes.NodeNG):
            key = self.get_singular_key(key)
        exists = key in self._data
        return exists

    def _resolve_name(self, name_node: NameLike) -> nodes.Assign | nodes.AnnAssign:
        """
        Helper method that resolves a name to its last assignment in the trace built so far. It isn't cached: a rule can
        resolve a name below the call that the checker visits, before the name's later assignments are traced, and a
        cache would keep that resolution after they are (#155).
        """
        if isinstance(name_node, nodes.AssignName):
            # Assign names don't need resolving.
            source_node = name_node
        elif isinstance(name_node, nodes.Subscript):
            if name_node.ctx == Context.Store:
                # If the subscript is being written to, it doesn't need to be resolved.
                source_node = name_node
            else:
                trace_exists = self.trace_exists(name_node)
                source_node = None
                if trace_exists:
                    trace = self.get_trace(name_node)
                    trace = check_type(trace, DataTrace)
                    source_node = trace.get_properties_at(name_node)
                if source_node is None:
                    # Fallback behavior when the subscript trace doesn't exist yet.
                    source_node = self._resolve_name(name_node.value)
                    return source_node
        else:
            # TODO: Replace this else clause with an error, and actively check for nodes.Name.
            # We resolve the name.
            trace = self.get_trace(name_node)
            if not isinstance(trace, DataTrace):
                raise TypeError(f"Expected DataTrace for trace, received {type(trace)}")
            source_node = trace.get_properties_at(name_node)
            if source_node is None:
                raise ValueError("source_node cannot be None.")
            if not isinstance(source_node, nodes.NodeNG):
                raise TypeError(f"Expected nodes.NodeNG for source_node, received {type(source_node)}")
        if isinstance(source_node.parent, nodes.Tuple):
            source_node = source_node.parent
        if not isinstance(source_node.parent, nodes.Assign | nodes.AnnAssign):
            raise NotImplementedError(f"Expected [`Assign`, `AnnAssign`], not {type(source_node.parent)}")
        return source_node.parent

    def _add_properties_at(self, node: nodes.NodeNG):
        trace = self.get_trace(node)
        if not isinstance(trace, DataTrace):
            raise TypeError(f"Expected DataTrace for trace, received {type(trace)}")
        trace.add_timestamp(node)


def _get_aliased_name(assign: nodes.Assign | nodes.AnnAssign, name_node: AstroidName) -> nodes.Name | None:
    """
    Returns the name that `name_node` is an alias of in `assign`, the assignment that it refers to: the assigned name of a
    target (`a` in `b = a`), or the name at the position of an element of a tuple target in an assigned tuple (`a` in
    `b, d = a, c`). Returns `None` when the target is assigned another value.
    """
    targets = [assign.target] if isinstance(assign, nodes.AnnAssign) else assign.targets
    for target in targets:
        if isinstance(target, nodes.Tuple):
            aliased_name = _get_aliased_element(target, assign.value, name_node)
            if aliased_name is not None:
                return aliased_name
        elif isinstance(target, nodes.AssignName) and target.name == name_node.name and isinstance(assign.value, nodes.Name):
            aliased_name = assign.value
            return aliased_name
    # The name is assigned a value other than a name, or a value is unpacked into it (e.g., `b` in `b, d = pair`), which
    # makes it an object of its own.
    return None


def _get_aliased_element(target: nodes.Tuple, value: nodes.NodeNG, name_node: AstroidName) -> nodes.Name | None:
    """Returns the name in the assigned tuple or list `value` at the position of `name_node` in the tuple `target`, if any."""
    if not isinstance(value, nodes.Tuple | nodes.List):
        # A value is unpacked into the elements (e.g., `b, d = pair`).
        return None
    elements = [*target.elts, *value.elts]
    if len(target.elts) != len(value.elts) or any(isinstance(element, nodes.Starred) for element in elements):
        # A starred element shifts the positions that the elements are assigned from.
        return None
    for target_element, value_element in zip(target.elts, value.elts):
        if isinstance(target_element, nodes.AssignName) and target_element.name == name_node.name:
            if not isinstance(value_element, nodes.Name):
                # The element is assigned a value other than a name.
                return None
            return value_element
    # The name is not an element of the target.
    return None


class _DataTracerKeyResolver(AstroidCommandHelper[_DataTraceKey | list[_DataTraceKey]]):
    """Helper class that resolves astroid objects to data trace keys."""

    def __init__(self, data_tracer: DataTracer):
        self._data_tracer = data_tracer
        super().__init__(command_prefix="_build_key_from_")

    def build_key_from(self, node: nodes.NodeNG, *, attribute_is_column: bool) -> _DataTraceKey | list[_DataTraceKey]:
        """Builds the key of `node`; `attribute_is_column` states whether `node`, an attribute, is a column (see `get_key`)."""
        trace_key = self.invoke_command(node, attribute_is_column=attribute_is_column)
        # NOTE: Don't do this. This breaks upstream logic.
        # TODO: Consider exclusively outputting a list; this probably simplifies stuff
        # if isinstance(trace_key, list) and len(trace_key) == 1:
        #     trace_key = trace_key[0]
        return trace_key

    def _build_key_from_name(self, node: AstroidName, *, attribute_is_column: bool) -> _DataTraceKey:
        key = _DataTraceKey(key=(node.name,), node=node)
        return key

    def _build_key_from_assignname(self, node: nodes.AssignName, *, attribute_is_column: bool) -> _DataTraceKey:
        key = self._build_key_from_name(node, attribute_is_column=attribute_is_column)
        return key

    def _build_key_from_attribute(
        self, node: nodes.Attribute | nodes.AssignAttr, *, attribute_is_column: bool
    ) -> list[_DataTraceKey]:
        """
        Builds the key of an attribute that is a column of its expression (e.g., `df.a`) as the key of the subscript of that
        column (e.g., `df["a"]`), so that both are traced together. The key is a list, like that of the subscript.
        """
        if not attribute_is_column:
            # TODO: Attributes that aren't columns have no key, such as those that change a frame in place (e.g.,
            # `df.index = ...`, #186) and the hyperparameters of an estimator (e.g., `rf.n_estimators = 500`, #182).
            raise NotImplementedError(f"Keys of attributes that aren't columns, received `{node.as_string()}`.")
        # Whether an attribute in the expression is a column (e.g., `df.a` in `df.a.b`) isn't stated, so it raises.
        root_key = self.build_key_from(node.expr, attribute_is_column=False)
        root_keys = root_key if isinstance(root_key, list) else [root_key]
        all_keys = [self.__get_column_key(ele, node, node.attrname) for ele in root_keys]
        return all_keys

    def _build_key_from_assignattr(self, node: nodes.AssignAttr, *, attribute_is_column: bool) -> list[_DataTraceKey]:
        all_keys = self._build_key_from_attribute(node, attribute_is_column=attribute_is_column)
        return all_keys

    def _build_key_from_subscript(self, node: nodes.Subscript, *, attribute_is_column: bool) -> list[_DataTraceKey]:
        all_keys = list()
        # Whether an attribute in the subscripted value is a column (e.g., `df.a` in `df.a[0]`) isn't stated, so it raises.
        root_key = self.build_key_from(node.value, attribute_is_column=False)
        if isinstance(root_key, list):
            for ele in root_key:
                trace_key = self.__get_key_from_slice_element(ele, node, node.slice)
                if isinstance(trace_key, list):
                    all_keys.extend(trace_key)
                else:
                    all_keys.append(trace_key)
        else:
            trace_key = self.__get_key_from_slice_element(root_key, node, node.slice)
            if isinstance(trace_key, list):
                all_keys.extend(trace_key)
            else:
                all_keys.append(trace_key)
        return all_keys

    def __get_key_from_slice_element(
        self, root_key: _DataTraceKey, parent_node: nodes.NodeNG, slice_node: nodes.NodeNG
    ) -> _DataTraceKey | list[_DataTraceKey]:
        """Helper method that resolves the keys of subscript slices."""
        if isinstance(slice_node, nodes.Const):
            trace_key = self.__get_column_key(root_key, parent_node, slice_node.value)
            return trace_key
        elif isinstance(slice_node, nodes.Name):
            slice_node_value = self._data_tracer.resolve_to_assigned_value_node(slice_node)
            if slice_node_value is None:
                raise ValueError("slice_node_value cannot be None.")
            if isinstance(slice_node_value, AstroidName):
                raise TypeError(f"Expected a resolved value for slice_node_value, received {type(slice_node_value)}")
            trace_key = self.__get_key_from_slice_element(root_key, parent_node, slice_node_value)
            return trace_key
        elif isinstance(slice_node, nodes.List):
            all_keys = list()
            for ele in slice_node.elts:
                if not isinstance(ele, nodes.NodeNG):
                    raise TypeError(f"Expected nodes.NodeNG for ele, received {type(ele)}")
                trace_key = self.__get_key_from_slice_element(root_key, parent_node, ele)
                if isinstance(trace_key, list):
                    all_keys.extend(trace_key)
                else:
                    all_keys.append(trace_key)
            return all_keys
        else:
            raise NotImplementedError(f"`__get_key_from_slice_element` with {type(slice_node)=}.")

    def __get_column_key(self, root_key: _DataTraceKey, parent_node: nodes.NodeNG, column_label: Any) -> _DataTraceKey:
        """Builds the key of the column `column_label` of the object with `root_key` (e.g., `("df", "[a]")` for `df["a"]`)."""
        key = (*root_key.key, format_as_subscript(column_label))
        trace_key = _DataTraceKey(key=key, node=parent_node)
        return trace_key

    def _build_key_from_tuple(self, node: nodes.Tuple | nodes.List, *, attribute_is_column: bool) -> list[_DataTraceKey]:
        all_keys = list()
        for ele in node.elts:
            if not isinstance(ele, nodes.NodeNG):
                raise TypeError(f"Expected nodes.NodeNG for ele, received {type(ele)}")
            # The flag doesn't apply to the elements (e.g., `df.a` in `df.a, b = ...`), as each can be a column or not.
            ele_key = self.build_key_from(ele, attribute_is_column=False)
            all_keys.append(ele_key)
        return all_keys

    def _build_key_from_list(self, node: nodes.List, *, attribute_is_column: bool) -> list[_DataTraceKey]:
        all_keys = self._build_key_from_tuple(node, attribute_is_column=attribute_is_column)
        return all_keys


def format_as_subscript(key: str) -> str:
    """Helper method to format strings as if it's a substring."""
    substring_key = _SUBSCRIPT_NAME_FORMAT.format(key)
    return substring_key
