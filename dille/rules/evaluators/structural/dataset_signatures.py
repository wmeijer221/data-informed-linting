"""
Structural signatures of datasets, for structural rules that compare datasets. Two datasets have equal signatures when they
are computed by the same operations on the same source data, regardless of the names they are assigned to.
"""

import inspect
from dataclasses import dataclass
from typing import TypeAlias

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext
from dille.util.importing.dynamic_imports import import_object

DatasetSignature: TypeAlias = tuple[object, ...]
DatasetSignatureCache: TypeAlias = dict[nodes.NodeNG, DatasetSignature]

# Following scikit-learn's duck typing, a class that implements this method is an estimator.
_ESTIMATOR_METHOD = "fit"


@dataclass(frozen=True)
class Assignment:
    """The value last assigned to a name, and the position of the name if it is unpacked from that value."""

    value: nodes.NodeNG
    tuple_index: int | None


def dataset_signature(node: nodes.NodeNG, context: RuleEvaluationContext, cache: DatasetSignatureCache) -> DatasetSignature:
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
        assignment = resolve_assignment(node, context)
        if assignment is None:
            signature = ("name", node.name)
            return signature
        value_signature = dataset_signature(assignment.value, context, cache)
        if assignment.tuple_index is None:
            return value_signature
        signature = ("tuple_item", value_signature, assignment.tuple_index)
        return signature

    if isinstance(node, nodes.Call):
        collapsed_input = get_collapsed_input(node, context)
        if collapsed_input is not None:
            signature = dataset_signature(collapsed_input, context, cache)
            return signature
        positional_inputs = _get_positional_inputs(node, context)
        arguments = tuple(dataset_signature(positional_input, context, cache) for positional_input in positional_inputs)
        keyword_arguments = tuple((keyword.arg, dataset_signature(keyword.value, context, cache)) for keyword in node.keywords)
        signature = ("call", arguments, keyword_arguments)
        return signature

    if isinstance(node, nodes.Subscript):
        value_signature = dataset_signature(node.value, context, cache)
        slice_string = node.slice.as_string()
        signature = ("subscript", value_signature, slice_string)
        return signature

    if isinstance(node, nodes.Attribute):
        # The object of an attribute is traced like any other data, so that the same attribute of a name that is
        # reassigned in between (e.g., `X.iloc`) differs.
        object_signature = dataset_signature(node.expr, context, cache)
        signature = ("attribute", object_signature, node.attrname)
        return signature

    signature = (type(node).__name__, node.as_string())
    return signature


def resolve_assignment(name: AstroidName, context: RuleEvaluationContext) -> Assignment | None:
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
    assignment = Assignment(value=statement.value, tuple_index=tuple_index)
    return assignment


def get_collapsed_input(call: nodes.Call, context: RuleEvaluationContext) -> nodes.NodeNG | None:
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
    receiver = get_data_receiver(call, context)
    if receiver is not None:
        positional_inputs.append(receiver)
    positional_inputs.extend(call.args)
    return positional_inputs


def get_data_receiver(call: nodes.Call, context: RuleEvaluationContext) -> nodes.NodeNG | None:
    """
    Returns the data that `call` is a method of (e.g., `df` in `df.drop(columns=...)`), or `None` when `call` is not
    called on data. That is the case for functions (e.g., `pandas.read_csv(...)`) and for methods of estimators (e.g.,
    `scaler.transform(X)`), which both process the data in their arguments instead.
    """
    if not isinstance(call.func, nodes.Attribute):
        return None  # A function that is called by its bare name (e.g., `len(X)`) has no receiver.
    receiver = call.func.expr
    receiver_root = receiver
    # The analysis preprocessing assigns a subscript to a name of its own before a method is called on it, so a receiver
    # is a name or an attribute of one (e.g., `df.values` in `df.values.reshape(...)`).
    while isinstance(receiver_root, nodes.Attribute):
        receiver_root = receiver_root.expr
    if not isinstance(receiver_root, AstroidName) or not context.state.data_tracer.trace_exists(receiver_root):
        # Modules (e.g., `pandas` in `pandas.read_csv(...)`) are imported rather than assigned, so they aren't traced.
        return None
    endpoint = context.state.call_name_resolver.resolve(call)
    if is_estimator_method(endpoint):
        # The result of an estimator's method (e.g., `scaler.fit_transform(X)`) must keep the signature of its argument,
        # so that fitting on transformed training data and evaluating on the untransformed data is still reported.
        return None
    return receiver


def is_estimator_method(endpoint: str | None) -> bool:
    """
    Check whether `endpoint`, a call as the call name resolver names it (e.g.,
    `sklearn.preprocessing.StandardScaler.transform`), is a method of an estimator. Following scikit-learn's duck typing,
    an estimator is a class that implements `fit`.
    """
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
