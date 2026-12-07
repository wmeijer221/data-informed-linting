"""Reusable checks for validation data usage."""

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from functools import partial
from types import MappingProxyType
from typing import Final, TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.structural.dataset_signatures import (
    DatasetSignature,
    DatasetSignatureCache,
    dataset_signature,
    get_collapsed_input,
    get_data_receiver,
    resolve_assignment,
)

# Methods of data whose result holds only rows of the data that they are called on (e.g., `X.head(800)`).
ROW_SELECTING_METHODS: Final[frozenset[str]] = frozenset(
    {"drop", "drop_duplicates", "dropna", "head", "query", "sample", "tail", "to_numpy"}
)
# Attributes of data that hold only its rows; the indexers among them select rows when subscripted (e.g., `X.iloc[:800]`).
ROW_SELECTING_ATTRIBUTES: Final[frozenset[str]] = frozenset({"iloc", "loc", "values"})
# Functions whose outputs each hold rows of the arrays that are passed to the mapped parameter.
SPLIT_ENDPOINTS: Final[Mapping[str, str]] = MappingProxyType(dict([("sklearn.model_selection.train_test_split", "arrays")]))
# Functions whose result holds every row of the datasets in the sequence that is passed to the mapped parameter.
CONCATENATION_ENDPOINTS: Final[Mapping[str, str]] = MappingProxyType(
    dict([("pandas.concat", "objs"), ("numpy.concatenate", "arrays"), ("numpy.vstack", "tup")])
)


@dataclass(frozen=True)
class RowLineageConfig:
    """
    The APIs that relate datasets by their rows: a row-selecting method or attribute, and each output of a split, holds
    only rows of its input, whereas a concatenation holds every row of its inputs.
    """

    row_selecting_methods: Collection[str] = ROW_SELECTING_METHODS
    row_selecting_attributes: Collection[str] = ROW_SELECTING_ATTRIBUTES
    split_endpoints: Mapping[str, str] = SPLIT_ENDPOINTS
    concatenation_endpoints: Mapping[str, str] = CONCATENATION_ENDPOINTS


DEFAULT_ROW_LINEAGE_CONFIG = RowLineageConfig()


def uses_distinct_validation_data(
    context: RuleEvaluationContext,
    *,
    fit_endpoints: Collection[str],
    training_data_parameter: str,
    validation_data_parameter: str,
    row_lineage: RowLineageConfig = DEFAULT_ROW_LINEAGE_CONFIG,
) -> bool:
    """
    Check whether a fitted predictor is evaluated on data distinct from its training data. The evaluated data is not
    distinct when it equals the training data or contains it; that is, when it holds a dataset that the training rows
    were selected from (e.g., `predict(X)` after `fit(X.iloc[:800])`). Evaluated data that holds only some of the
    training rows (e.g., `predict(X_test)` after `fit(pandas.concat([X_train, X_test]))`) overlaps with the training data
    instead, which is the concern of the rule for overlapping training and test data.
    """
    fit_call = context.state.call_tracer.get_last_call_of_type(context.call_node, fit_endpoints)
    if fit_call is None:
        raise DilleException(f"Could not find a previous fit call for {fit_endpoints}.")

    fit_kwargs = context.state.node_kwarg_resolver.get(fit_call, set_defaults=False)
    training_data = fit_kwargs.get_node(keyword=training_data_parameter)
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    validation_data = kwargs.get_node(keyword=validation_data_parameter)

    contains_training = contains_training_data(context, training_data, validation_data, row_lineage=row_lineage)
    uses_distinct_data = not contains_training
    return uses_distinct_data


def contains_training_data(
    context: RuleEvaluationContext,
    training_data: nodes.NodeNG,
    evaluated_data: nodes.NodeNG,
    *,
    row_lineage: RowLineageConfig = DEFAULT_ROW_LINEAGE_CONFIG,
) -> bool:
    """
    Check whether `evaluated_data` equals `training_data` or contains it; that is, whether it holds a dataset that the
    training rows were selected from (see `uses_distinct_validation_data`).
    """
    # Shared between all signatures so that common ancestors yield the very same sub-signature objects; tuple comparison
    # skips identical elements, which keeps the comparisons below linear. Signatures are compared rather than hashed
    # (e.g., in a set), as hashing a tuple hashes its shared sub-signatures again every time it reaches them.
    signature_cache: DatasetSignatureCache = dict()
    expand_training_data = partial(_get_row_sources, row_lineage=row_lineage)
    training_sources = _collect_signatures(training_data, context, signature_cache, expand=expand_training_data)
    expand_evaluated_data = partial(_get_concatenated_parts, concatenation_endpoints=row_lineage.concatenation_endpoints)
    evaluated_parts = _collect_signatures(evaluated_data, context, signature_cache, expand=expand_evaluated_data)
    # Both lists start with the signature of the data itself, so this includes evaluating on the training data itself.
    contains_training = any(part == source for part in evaluated_parts for source in training_sources)
    return contains_training


_NodeExpander: TypeAlias = Callable[[nodes.NodeNG, RuleEvaluationContext], list[nodes.NodeNG]]


def _collect_signatures(
    node: nodes.NodeNG,
    context: RuleEvaluationContext,
    cache: DatasetSignatureCache,
    *,
    expand: _NodeExpander,
) -> list[DatasetSignature]:
    """
    Returns the signatures of `node` and of every node that `expand` reaches from it, transitively. Each node is visited
    once, as datasets commonly reach the same ancestor along several paths (e.g., both `X` and `y` from `df`).
    """
    signatures = list()
    visited = set()
    pending = [node]
    while len(pending) > 0:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        signature = dataset_signature(current, context, cache)
        signatures.append(signature)
        next_nodes = expand(current, context)
        pending.extend(next_nodes)
    return signatures


def _get_row_sources(
    node: nodes.NodeNG, context: RuleEvaluationContext, *, row_lineage: RowLineageConfig
) -> list[nodes.NodeNG]:
    """
    Returns the datasets that `node` holds only rows of, such as `X` for `X.iloc[:800]`, `X.head(800)`, or the training
    split of `X`. Any subscript selects rows of its object, as a column selection keeps all of them.
    """
    sources = _get_same_data(node, context)
    if isinstance(node, AstroidName):
        split_inputs = _get_split_inputs(node, context, split_endpoints=row_lineage.split_endpoints)
        sources.extend(split_inputs)
    elif isinstance(node, nodes.Subscript):
        sources.append(node.value)
    elif isinstance(node, nodes.Attribute) and node.attrname in row_lineage.row_selecting_attributes:
        sources.append(node.expr)
    elif (
        isinstance(node, nodes.Call)
        and isinstance(node.func, nodes.Attribute)
        and node.func.attrname in row_lineage.row_selecting_methods
    ):
        receiver = get_data_receiver(node, context)
        if receiver is not None:
            sources.append(receiver)
    return sources


def _get_split_inputs(
    name: AstroidName, context: RuleEvaluationContext, *, split_endpoints: Mapping[str, str]
) -> list[nodes.NodeNG]:
    """
    Returns the arrays that `name` holds rows of when it is unpacked from a split, such as `X` and `y` for `X_train` in
    `X_train, X_test, y_train, y_test = train_test_split(X, y)`.
    """
    split_inputs = list()
    assignment = resolve_assignment(name, context)
    if assignment is None or assignment.tuple_index is None or not isinstance(assignment.value, nodes.Call):
        return split_inputs
    parameter = _get_endpoint_parameter(assignment.value, context, endpoints=split_endpoints)
    if parameter is None:
        return split_inputs
    kwargs = context.state.node_kwarg_resolver.get(assignment.value, set_defaults=False)
    # The arrays are passed as variadic arguments (`*arrays`), which are bound as a list.
    arrays = kwargs.get(keyword=parameter, obj_type=list)
    split_inputs.extend(arrays)
    return split_inputs


def _get_concatenated_parts(
    node: nodes.NodeNG, context: RuleEvaluationContext, *, concatenation_endpoints: Mapping[str, str]
) -> list[nodes.NodeNG]:
    """Returns the datasets that `node` holds every row of, such as `X_train` for `pandas.concat([X_train, X_test])`."""
    parts = _get_same_data(node, context)
    if isinstance(node, nodes.List | nodes.Tuple):
        # A sequence is reached as the datasets that are concatenated.
        parts.extend(node.elts)
    elif isinstance(node, nodes.Call):
        parameter = _get_endpoint_parameter(node, context, endpoints=concatenation_endpoints)
        if parameter is not None:
            kwargs = context.state.node_kwarg_resolver.get(node, set_defaults=False)
            concatenated = kwargs.get_node(keyword=parameter)
            parts.append(concatenated)
    return parts


def _get_endpoint_parameter(call: nodes.Call, context: RuleEvaluationContext, *, endpoints: Mapping[str, str]) -> str | None:
    """Returns the parameter that `endpoints` maps the function called by `call` to, or `None` if it maps no such function."""
    endpoint = context.state.call_name_resolver.resolve(call)
    if endpoint is None:
        return None  # A call that can't be resolved isn't known to call any of the endpoints.
    parameter = endpoints.get(endpoint)
    return parameter


def _get_same_data(node: nodes.NodeNG, context: RuleEvaluationContext) -> list[nodes.NodeNG]:
    """
    Returns the node whose signature `node` has, if there is one: the value assigned to a name, or the only input of a
    call (e.g., `X` for `scaler.transform(X)`; see `get_collapsed_input`).
    """
    same_data = list()
    if isinstance(node, AstroidName):
        assignment = resolve_assignment(node, context)
        if assignment is not None and assignment.tuple_index is None:
            same_data.append(assignment.value)
    elif isinstance(node, nodes.Call):
        collapsed_input = get_collapsed_input(node, context)
        if collapsed_input is not None:
            same_data.append(collapsed_input)
    return same_data
