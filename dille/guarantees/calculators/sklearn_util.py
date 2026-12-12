"""Shared transfer helpers for fitted scikit-learn transformers."""

from collections.abc import Callable, Sequence
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.node_timestamp import get_timestamp_from
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.util import get_target_from_previous_or_self
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns
from dille.util.check_type import check_type

PRESERVED_FLOAT_DTYPES = ("float64", "float32", "float16")
DEFAULT_FLOAT_DTYPE = "float64"
_SET_OUTPUT_METHOD = ".set_output"


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def constructor_value_is(context: GuaranteeCalculationContext, *, parameter: str, expected: Any) -> bool:
    """Tests whether a constructor argument statically resolves to the expected value."""
    kwargs = get_constructor_kwargs(context)
    value = kwargs.get_const(keyword=parameter)
    is_expected = value == expected
    return is_expected


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def get_constructor_kwargs(context: GuaranteeCalculationContext) -> EnrichedKwargs:
    """Returns the arguments of the constructor of the estimator on which the current method is called."""
    call_node = check_type(context.node, nodes.Call)
    constructor = context.state.call_tracer.get_constructor_of(call_node)
    constructor = check_type(constructor, nodes.Call)
    kwargs = context.state.node_kwarg_resolver.get(constructor)
    return kwargs


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def get_fitted_input(
    context: GuaranteeCalculationContext,
    *,
    estimator_endpoint: str,
    data_parameter: str = "X",
) -> nodes.NodeNG:
    """
    Returns the data the estimator was fitted on: the input of the current call
    for `fit_transform`, and the input of the most recent fitting call otherwise.
    """
    called_endpoint = context.state.call_name_resolver.resolve(context.node)
    from_previous: Sequence[str] | None = None
    if called_endpoint != f"{estimator_endpoint}.fit_transform":
        from_previous = (f"{estimator_endpoint}.fit", f"{estimator_endpoint}.fit_transform")
    fit_data = get_target_from_previous_or_self(
        context,
        target=data_parameter,
        previous_target=data_parameter,
        from_previous=from_previous,
    )
    if not isinstance(fit_data, nodes.NodeNG):
        raise TypeError(f"Expected nodes.NodeNG for the fitted input, received {type(fit_data)}")
    return fit_data


def get_float_output_dtype(
    context: GuaranteeCalculationContext,
    *,
    data_parameter: str = "X",
    preserved_float_dtypes: Sequence[str] = PRESERVED_FLOAT_DTYPES,
    default_float_dtype: str = DEFAULT_FLOAT_DTYPE,
) -> str:
    """
    Calculates the dtype of transformers that validate their input with sklearn's
    `FLOAT_DTYPES`: floating inputs keep their precision, other inputs become float64.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword=data_parameter)
    input_dtype = context.state.property_resolver.get_property(node=data, property="dtype", column_name=context.target_column)
    output_dtype = input_dtype if input_dtype in preserved_float_dtypes else default_float_dtype
    return output_dtype


def transformer_output_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    """
    Calculates the `is_nd_array` property of a transformer's output. scikit-learn transformers return NumPy arrays,
    unless `set_output` configures another container, which is not resolved.
    """
    # TODO: The global configuration (`sklearn.set_config(transform_output=...)`) is not considered.
    call_node = check_type(context.node, nodes.Call)
    call_time = get_timestamp_from(call_node)
    traced_calls = context.state.call_tracer.get_trace(call_node)
    for traced_call in traced_calls:
        if not isinstance(traced_call, nodes.Call):
            continue
        traced_call_time = get_timestamp_from(traced_call)
        if traced_call_time >= call_time:
            continue
        endpoint = context.state.call_name_resolver.resolve(traced_call)
        if isinstance(endpoint, str) and endpoint.endswith(_SET_OUTPUT_METHOD):
            raise GuaranteeNotImplementedError("The output container configured with `set_output` is not resolved")
    # Without `set_output`, scikit-learn transformers return NumPy arrays.
    return True


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def get_empty_fitted_features(
    context: GuaranteeCalculationContext, *, estimator_endpoint: str, data_parameter: str = "X"
) -> list[int]:
    """
    Returns the positions of the features that have no value in the data the estimator was fitted on (`nunique` 0).
    Imputers drop these features unless `keep_empty_features=True`.
    """
    fit_data = get_fitted_input(context, estimator_endpoint=estimator_endpoint, data_parameter=data_parameter)
    columns = context.state.property_resolver.get_property(node=fit_data, property="columns")
    empty_features = [
        position
        for position, column in enumerate(columns)
        if context.state.property_resolver.get_property(node=fit_data, property="nunique", column_name=column) == 0
    ]
    return empty_features


def calculate_component_structure(
    context: GuaranteeCalculationContext,
    *,
    prefix: str,
    get_component_count: Callable[[GuaranteeCalculationContext, int, int], int],
) -> Any:
    """
    Calculates `columns`, `column_count`, `row_count`, `shape`, or `hasna` of the components of a decomposition or
    embedding of `X` (e.g., TruncatedSVD or TSNE), which are labelled `<prefix>0`, `<prefix>1`, ..., as by
    `get_feature_names_out()`. `get_component_count` receives the input's `row_count` and `column_count`. These
    estimators reject missing values, so no component has any.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    row_count, column_count = context.state.property_resolver.get_properties(
        node=data, properties=["row_count", "column_count"]
    )
    component_count = get_component_count(context, row_count, column_count)
    columns = [f"{prefix}{index}" for index in range(component_count)]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        return component_count
    if context.property_name == "row_count":
        return row_count
    # Raises a `KeyError` if the target column is not a component.
    select_target_columns(context, columns)
    if context.property_name == "hasna":
        # Missing values are rejected before fitting.
        return False
    shape = (row_count, component_count) if context.target_column is None else (row_count,)
    return shape
