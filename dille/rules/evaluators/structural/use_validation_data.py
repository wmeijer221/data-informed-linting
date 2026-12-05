"""Reusable checks for validation data usage."""

import inspect
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.importing.dynamic_imports import import_object

DatasetSignature: TypeAlias = tuple[object, ...]
DatasetSignatureCache: TypeAlias = dict[nodes.NodeNG, DatasetSignature]

# Following scikit-learn's duck typing, a class that implements this method is an estimator.
_ESTIMATOR_METHOD = "fit"

# Methods of data whose result holds only rows of the data that they are called on (e.g., `X.head(800)`).
ROW_SELECTING_METHODS: Final[frozenset[str]] = frozenset(
    {"drop", "drop_duplicates", "dropna", "head", "query", "sample", "tail", "to_numpy"}
)
# Attributes of data that hold only its rows; the indexers among them select rows when subscripted (e.g., `X.iloc[:800]`).
ROW_SELECTING_ATTRIBUTES: Final[frozenset[str]] = frozenset({"iloc", "loc", "values"})
# Functions whose outputs each hold rows of the arrays that are passed to the mapped parameter.
SPLIT_ENDPOINTS: Final[Mapping[str, str]] = MappingProxyType({"sklearn.model_selection.train_test_split": "arrays"})
# Functions whose result holds every row of the datasets in the sequence that is passed to the mapped parameter.
CONCATENATION_ENDPOINTS: Final[Mapping[str, str]] = MappingProxyType(
    {"pandas.concat": "objs", "numpy.concatenate": "arrays", "numpy.vstack": "tup"}
)


@dataclass(frozen=True)
class RowLineageConfig:
    """
    The APIs that relate datasets by their rows: a row-selecting method or attribute, and each output of a split, holds
    only rows of its input, whereas a concatenation holds every row of its inputs.
    """

    row_selecting_methods: Collection[str] = ROW_SELECTING_METHODS
    row_selecting_attributes: Collection[str] = ROW_SELECTING_ATTRIBUTES
    split_endpoints: Mapping[str, str] = field(default_factory=lambda: SPLIT_ENDPOINTS)
    concatenation_endpoints: Mapping[str, str] = field(default_factory=lambda: CONCATENATION_ENDPOINTS)


DEFAULT_ROW_LINEAGE_CONFIG = RowLineageConfig()


@dataclass(frozen=True)
class _Assignment:
    """The value last assigned to a name, and the position of the name if it is unpacked from that value."""

    value: nodes.NodeNG
    tuple_index: int | None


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

    # Shared between all signatures so that common ancestors yield the very same sub-signature objects; tuple comparison
    # skips identical elements, which keeps the comparisons below linear. Signatures are compared rather than hashed
    # (e.g., in a set), as hashing a tuple hashes its shared sub-signatures again every time it reaches them.
    signature_cache: DatasetSignatureCache = dict()
    training_sources = _collect_signatures(training_data, context, signature_cache, row_lineage, expand=_get_row_sources)
    evaluated_parts = _collect_signatures(
        validation_data, context, signature_cache, row_lineage, expand=_get_concatenated_parts
    )
    # Both lists start with the signature of the data itself, so this includes evaluating on the training data itself.
    contains_training_data = any(part == source for part in evaluated_parts for source in training_sources)
    uses_distinct_data = not contains_training_data
    return uses_distinct_data


_NodeExpander: TypeAlias = Callable[[nodes.NodeNG, RuleEvaluationContext, RowLineageConfig], list[nodes.NodeNG]]


def _collect_signatures(
    node: nodes.NodeNG,
    context: RuleEvaluationContext,
    cache: DatasetSignatureCache,
    row_lineage: RowLineageConfig,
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
        signature = _dataset_signature(current, context, cache)
        signatures.append(signature)
        next_nodes = expand(current, context, row_lineage)
        pending.extend(next_nodes)
    return signatures


def _get_row_sources(node: nodes.NodeNG, context: RuleEvaluationContext, row_lineage: RowLineageConfig) -> list[nodes.NodeNG]:
    """
    Returns the datasets that `node` holds only rows of, such as `X` for `X.iloc[:800]`, `X.head(800)`, or the training
    split of `X`. Any subscript selects rows of its object, as a column selection keeps all of them.
    """
    sources = _get_same_data(node, context)
    if isinstance(node, AstroidName):
        split_inputs = _get_split_inputs(node, context, row_lineage)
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
        receiver = _get_data_receiver(node, context)
        if receiver is not None:
            sources.append(receiver)
    return sources


def _get_split_inputs(name: AstroidName, context: RuleEvaluationContext, row_lineage: RowLineageConfig) -> list[nodes.NodeNG]:
    """
    Returns the arrays that `name` holds rows of when it is unpacked from a split, such as `X` and `y` for `X_train` in
    `X_train, X_test, y_train, y_test = train_test_split(X, y)`.
    """
    split_inputs = list()
    assignment = _resolve_assignment(name, context)
    if assignment is None or assignment.tuple_index is None or not isinstance(assignment.value, nodes.Call):
        return split_inputs
    parameter = _get_endpoint_parameter(assignment.value, context, endpoints=row_lineage.split_endpoints)
    if parameter is None:
        return split_inputs
    kwargs = context.state.node_kwarg_resolver.get(assignment.value, set_defaults=False)
    # The arrays are passed as variadic arguments (`*arrays`), which are bound as a list.
    arrays = kwargs.get(keyword=parameter, obj_type=list)
    split_inputs.extend(arrays)
    return split_inputs


def _get_concatenated_parts(
    node: nodes.NodeNG, context: RuleEvaluationContext, row_lineage: RowLineageConfig
) -> list[nodes.NodeNG]:
    """Returns the datasets that `node` holds every row of, such as `X_train` for `pandas.concat([X_train, X_test])`."""
    parts = _get_same_data(node, context)
    if isinstance(node, nodes.List | nodes.Tuple):
        # A sequence is reached as the datasets that are concatenated.
        parts.extend(node.elts)
    elif isinstance(node, nodes.Call):
        parameter = _get_endpoint_parameter(node, context, endpoints=row_lineage.concatenation_endpoints)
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
    call (e.g., `X` for `scaler.transform(X)`; see `_get_collapsed_input`).
    """
    same_data = list()
    if isinstance(node, AstroidName):
        assignment = _resolve_assignment(node, context)
        if assignment is not None and assignment.tuple_index is None:
            same_data.append(assignment.value)
    elif isinstance(node, nodes.Call):
        collapsed_input = _get_collapsed_input(node, context)
        if collapsed_input is not None:
            same_data.append(collapsed_input)
    return same_data


def _dataset_signature(node: nodes.NodeNG, context: RuleEvaluationContext, cache: DatasetSignatureCache) -> DatasetSignature:
    """
    Memoized entry point of `_compute_dataset_signature`. Datasets commonly reach the same
    ancestor through multiple arguments (e.g., `pd.merge(df, df)`), so walking them without
    a cache is exponential in the number of such steps.
    """
    if node in cache:
        cached_signature = cache[node]
        return cached_signature
    signature = _compute_dataset_signature(node, context, cache)
    cache[node] = signature
    return signature


def _compute_dataset_signature(
    node: nodes.NodeNG, context: RuleEvaluationContext, cache: DatasetSignatureCache
) -> DatasetSignature:
    if isinstance(node, AstroidName):
        assignment = _resolve_assignment(node, context)
        if assignment is None:
            signature = ("name", node.name)
            return signature
        value_signature = _dataset_signature(assignment.value, context, cache)
        if assignment.tuple_index is None:
            return value_signature
        signature = ("tuple_item", value_signature, assignment.tuple_index)
        return signature

    if isinstance(node, nodes.Call):
        collapsed_input = _get_collapsed_input(node, context)
        if collapsed_input is not None:
            signature = _dataset_signature(collapsed_input, context, cache)
            return signature
        positional_inputs = _get_positional_inputs(node, context)
        arguments = tuple(_dataset_signature(positional_input, context, cache) for positional_input in positional_inputs)
        keyword_arguments = tuple((keyword.arg, _dataset_signature(keyword.value, context, cache)) for keyword in node.keywords)
        signature = ("call", arguments, keyword_arguments)
        return signature

    if isinstance(node, nodes.Subscript):
        value_signature = _dataset_signature(node.value, context, cache)
        slice_string = node.slice.as_string()
        signature = ("subscript", value_signature, slice_string)
        return signature

    if isinstance(node, nodes.Attribute):
        # The object of an attribute is traced like any other data, so that the same attribute of a name that is
        # reassigned in between (e.g., `X.iloc`) differs.
        object_signature = _dataset_signature(node.expr, context, cache)
        signature = ("attribute", object_signature, node.attrname)
        return signature

    signature = (type(node).__name__, node.as_string())
    return signature


def _resolve_assignment(name: AstroidName, context: RuleEvaluationContext) -> _Assignment | None:
    """Returns the value that was last assigned to `name` where it is used, or `None` if `name` isn't traced."""
    data_tracer = context.state.data_tracer
    if not data_tracer.trace_exists(name):
        return None  # Names that are never assigned (e.g., imported modules) aren't traced.
    trace = data_tracer.get_singular_trace(name)
    assigned_name = trace.get_properties_at(name)
    if not isinstance(assigned_name, nodes.AssignName):
        raise DilleException(f"Could not find an assignment for dataset {name.name}.")
    assignment_target = assigned_name.parent
    statement = assignment_target
    tuple_index = None
    if isinstance(assignment_target, nodes.Tuple):
        tuple_index = assignment_target.elts.index(assigned_name)
        statement = assignment_target.parent
    if not isinstance(statement, nodes.Assign | nodes.AnnAssign) or statement.value is None:
        raise DilleException(f"Could not find an assigned value for dataset {name.name}.")
    assignment = _Assignment(value=statement.value, tuple_index=tuple_index)
    return assignment


def _get_collapsed_input(call: nodes.Call, context: RuleEvaluationContext) -> nodes.NodeNG | None:
    """
    Returns the only input of `call` if it has no other, such as `X` for `scaler.transform(X)` or `X.to_numpy()`. Such a
    call has the signature of its input, so that transformations of the training data are recognized as that data.
    """
    positional_inputs = _get_positional_inputs(call, context)
    if len(positional_inputs) != 1 or len(call.keywords) != 0:
        return None  # A call with several inputs (or none) combines them into data of its own.
    collapsed_input = positional_inputs[0]
    return collapsed_input


def _get_positional_inputs(call: nodes.Call, context: RuleEvaluationContext) -> list[nodes.NodeNG]:
    """
    Returns the positional inputs of `call`. The data that a method is called on (e.g., `df` in `df.drop(columns=...)`)
    is its implicit first input; without it, the same method called on distinct datasets would yield the same signature.
    """
    positional_inputs = list()
    receiver = _get_data_receiver(call, context)
    if receiver is not None:
        positional_inputs.append(receiver)
    positional_inputs.extend(call.args)
    return positional_inputs


def _get_data_receiver(call: nodes.Call, context: RuleEvaluationContext) -> nodes.NodeNG | None:
    """
    Returns the data that `call` is a method of (e.g., `df` in `df.drop(columns=...)`), or `None` when `call` is not
    called on data. That is the case for functions (e.g., `pandas.read_csv(...)`) and for methods of estimators (e.g.,
    `scaler.transform(X)`), which both process the data in their arguments instead.
    """
    if not isinstance(call.func, nodes.Attribute):
        return None  # A function that is called by its bare name (e.g., `len(X)`) has no receiver.
    receiver = call.func.expr
    receiver_root = receiver
    while isinstance(receiver_root, nodes.Attribute | nodes.Subscript):
        # The object of an attribute or a subscript (e.g., `df` in `df.values.reshape(...)`) is the data.
        receiver_root = receiver_root.value if isinstance(receiver_root, nodes.Subscript) else receiver_root.expr
    if not isinstance(receiver_root, AstroidName) or not context.state.data_tracer.trace_exists(receiver_root):
        # Modules (e.g., `pandas` in `pandas.read_csv(...)`) are imported rather than assigned, so they aren't traced.
        return None
    if _is_estimator_method(call, context):
        # The result of an estimator's method (e.g., `scaler.fit_transform(X)`) must keep the signature of its argument,
        # so that fitting on transformed training data and evaluating on the untransformed data is still reported.
        return None
    return receiver


def _is_estimator_method(call: nodes.Call, context: RuleEvaluationContext) -> bool:
    endpoint = context.state.call_name_resolver.resolve(call)
    if endpoint is None:
        # The name resolver fails on some data receivers (e.g., ones unpacked from `train_test_split`), whereas estimators
        # are typically constructed directly, so an unresolved receiver is assumed to be data.
        return False
    owner_name, _, _ = endpoint.rpartition(".")
    try:
        owner = import_object(owner_name)
    except ImportError:
        # The resolved owner can't always be imported (e.g., when its library isn't installed); without its class, the
        # receiver can't be shown to be an estimator.
        return False
    is_estimator = inspect.isclass(owner) and hasattr(owner, _ESTIMATOR_METHOD)
    return is_estimator
