from collections.abc import Collection, Iterable, Sequence
from typing import TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.base.checker_state import CheckerState
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS
from dille.util.check_type import check_type

_TransformationCacheKey: TypeAlias = tuple[nodes.NodeNG, frozenset[str] | None]
_TransformationCache: TypeAlias = dict[_TransformationCacheKey, bool]


def has_illegal_stateful_transformation_before_splitting(
    context: RuleEvaluationContext,
    *,
    splitting_endpoint: nodes.Call,
    dataset_parameter_name: str,
    illegal_transformations: Collection[str] = ILLEGAL_STATEFUL_TRANSFORMATION_ENDPOINTS,
) -> bool:
    """Return whether any dataset in a collection has an illegal transformation."""
    kwargs = context.state.node_kwarg_resolver.get(splitting_endpoint)
    input_data = kwargs.get(keyword=dataset_parameter_name)
    # Shared between all datasets, as they commonly stem from the same source (e.g., `X` and `y` from one DataFrame).
    cache: _TransformationCache = dict()
    if isinstance(input_data, Sequence):
        result = any(
            _has_illegal_transformation(argument, context.state, illegal_transformations, selected_columns=None, cache=cache)
            for argument in input_data
        )
    else:
        result = _has_illegal_transformation(
            input_data, context.state, illegal_transformations, selected_columns=None, cache=cache
        )
    return result


def _has_illegal_transformation(
    node: nodes.NodeNG,
    state: CheckerState,
    illegal_transformations: Collection[str],
    selected_columns: set[str] | None,
    cache: _TransformationCache,
) -> bool:
    """
    Memoized entry point of `_compute_has_illegal_transformation`. Data traces reach the same
    nodes through many paths (e.g., every column-wise update of a DataFrame adds a sub-trace
    that leads back to that DataFrame), so walking them without a cache is exponential.
    The result depends on the selected columns too, as those narrow along the path.
    """
    frozen_columns = frozenset(selected_columns) if selected_columns is not None else None
    cache_key: _TransformationCacheKey = (node, frozen_columns)
    if cache_key in cache:
        cached_result = cache[cache_key]
        return cached_result
    result = _compute_has_illegal_transformation(node, state, illegal_transformations, selected_columns, cache)
    cache[cache_key] = result
    return result


def _compute_has_illegal_transformation(
    node: nodes.NodeNG,
    state: CheckerState,
    illegal_transformations: Collection[str],
    selected_columns: set[str] | None,
    cache: _TransformationCache,
) -> bool:
    if isinstance(node, AstroidName):
        trace_keys = state.data_tracer.get_key(node, include_sub_keys=True)
        if not isinstance(trace_keys, list):
            trace_keys = [trace_keys]
        for trace_key in trace_keys:
            if not state.data_tracer.trace_exists(trace_key):
                continue
            trace = state.data_tracer.get_trace_with_key(trace_key)
            if trace is None:
                continue
            property_node = trace.get_properties_at(node)
            if property_node is None:
                continue
            property_node = check_type(property_node, (nodes.AssignName, nodes.Name, nodes.Subscript, nodes.AssignAttr))
            resolved = state.data_tracer.resolve_to_assigned_value_node(property_node)
            if resolved is None or resolved is node:
                continue
            has_illegal_transoforms = _has_illegal_transformation(
                resolved, state, illegal_transformations, selected_columns, cache
            )
            if has_illegal_transoforms:
                return has_illegal_transoforms
        return False

    if isinstance(node, nodes.Subscript):
        columns = _selected_columns(node, state)
        if columns is not None:
            if selected_columns is None:
                selected_columns = columns
            else:
                selected_columns = selected_columns.intersection(columns)
        has_illegal_transoforms = _has_illegal_transformation(
            node.value, state, illegal_transformations, selected_columns, cache
        )
        return has_illegal_transoforms

    if not isinstance(node, nodes.Call):
        return False

    endpoint = state.call_name_resolver.resolve(node)
    if endpoint in illegal_transformations:
        transformed_input = _get_data_argument(node)
        transformed_columns = _columns_from_input(transformed_input, state)
        if selected_columns is None or transformed_columns is None:
            return True
        return bool(selected_columns.intersection(transformed_columns))

    for data_argument in _get_data_arguments(node):
        has_illegal_transoforms = _has_illegal_transformation(
            data_argument, state, illegal_transformations, selected_columns, cache
        )
        if has_illegal_transoforms:
            # One illegally transformed data argument suffices; the others don't need to be checked.
            return True
    return False


def _get_data_arguments(node: nodes.Call) -> Iterable[nodes.NodeNG]:
    # TODO: This assumes that every positional argument is a data argument (#97).
    return node.args


def _get_data_argument(node: nodes.Call) -> nodes.NodeNG | None:
    # TODO: This assumes that the first positional argument is the data argument (#97).
    return node.args[0] if node.args else None


def _columns_from_input(node: nodes.NodeNG | None, state: CheckerState) -> set[str] | None:
    if isinstance(node, nodes.Subscript):
        return _selected_columns(node, state)
    return None


def _selected_columns(node: nodes.Subscript, state: CheckerState) -> set[str] | None:
    slice_node = node.slice
    if isinstance(slice_node, AstroidName):
        if not state.data_tracer.trace_exists(slice_node):
            return None
        resolved = state.data_tracer.resolve_to_assigned_value_node(slice_node)
        if resolved is None:
            return None
        slice_node = resolved
    if isinstance(slice_node, nodes.List):
        columns = {
            element.value for element in slice_node.elts if isinstance(element, nodes.Const) and isinstance(element.value, str)
        }
        return columns if len(columns) == len(slice_node.elts) else None
    if isinstance(slice_node, nodes.Const) and isinstance(slice_node.value, str):
        return {slice_node.value}
    return None
