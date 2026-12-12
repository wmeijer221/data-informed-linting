"""
Guarantees of `sklearn.preprocessing.PolynomialFeatures.fit_transform`, which generates the monomials of the input
columns up to `degree`. The output columns are labelled like `get_feature_names_out()` (e.g., `1`, `a`, `a^2`, `a b`).
They only depend on the number of input columns and the arguments, so they are obtained from scikit-learn itself, by
fitting the same transformer on a placeholder matrix with as many columns as the input.

PolynomialFeatures rejects missing values, so no output column has any.
"""

from typing import Any

import astroid.nodes as nodes
import numpy
import sklearn.preprocessing

from dille.astroid_tools.static_values import resolve_static_value
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs
from dille.guarantees.calculators.value_mapping import map_value_counts
from dille.guarantees.decorators import guarantee, multi_guarantee, non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import select_target_columns

_ENDPOINT = "sklearn.preprocessing.PolynomialFeatures.fit_transform"


@guarantee(
    guarantee_id="PF-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape", "hasna"),
)
def polynomial_features_structure(context: GuaranteeCalculationContext) -> Any:
    """The columns are the monomials in the order of `get_feature_names_out()`; every row is kept."""
    names, _ = _get_monomials(context)
    if context.property_name == "columns":
        target_columns = select_target_columns(context, names)
        return target_columns
    if context.property_name == "column_count":
        column_count = len(names)
        return column_count
    select_target_columns(context, names)
    if context.property_name == "hasna":
        # Missing values are rejected before transforming.
        return False
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, len(names)) if context.target_column is None else (row_count,)
    return shape


@guarantee(
    guarantee_id="PF-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique",),
    precondition=lambda context: not _is_product_of_features(context),
)
def polynomial_features_single_feature_nunique(context: GuaranteeCalculationContext) -> int:
    """
    The bias column is constant. A power of a single feature maps every value on its own, so its distinct values follow
    from mapping the feature's distinct values (multiplying repeatedly, as scikit-learn does); for the first power, they
    are the feature's own values.
    """
    exponents = _get_target_exponents(context)
    data = _get_input(context)
    if sum(exponents.values()) == 0:
        row_count = context.state.property_resolver.get_property(node=data, property="row_count")
        nunique = 1 if row_count > 0 else 0
        return nunique
    [(feature, exponent)] = exponents.items()
    mapped = map_value_counts(
        context, node=data, column=feature, function=lambda value: _power(value, exponent), maps_missing_values=False
    )
    nunique = mapped.get_property("nunique")
    return nunique


@non_derivable_guarantee(
    guarantee_id="PF-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique",),
    precondition=lambda context: _is_product_of_features(context),
    reason="Interaction terms depend on the joint distribution of their factors",
)
def polynomial_features_interaction_nunique() -> None:
    """The products of two features depend on how their values are paired in the rows."""


@non_derivable_guarantee(
    guarantee_id="PF-0004",
    api_endpoint=_ENDPOINT,
    applies_to=("spearman",),
    reason="Interaction and power terms depend on the joint distribution of their factors",
)
def polynomial_features_correlation() -> None:
    """Correlations are calculated against every column, including the interaction terms."""


@multi_guarantee(
    guarantee_id="PF-0005",
    api_endpoints=(_ENDPOINT,),
    applies_to=INDEX_PROPERTIES,
)
def polynomial_features_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _get_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    return data


def _get_monomials(context: GuaranteeCalculationContext) -> tuple[list[str], list[dict[Any, int]]]:
    """Returns the name of every output column with the exponent of every input column that it multiplies."""
    data = _get_input(context)
    data_columns = context.state.property_resolver.get_property(node=data, property="columns")
    columns = list(data_columns)
    constructor_kwargs = get_constructor_kwargs(context)
    if constructor_kwargs.is_default_kwarg(keyword="degree"):
        degree = constructor_kwargs.get_const(keyword="degree")
    else:
        degree = resolve_static_value(context.state.data_tracer, node=constructor_kwargs.get_node(keyword="degree"))
    if isinstance(degree, list):
        degree = tuple(degree)
    interaction_only = constructor_kwargs.get_const(keyword="interaction_only")
    include_bias = constructor_kwargs.get_const(keyword="include_bias")
    transformer = sklearn.preprocessing.PolynomialFeatures(
        degree=degree, interaction_only=interaction_only, include_bias=include_bias
    )
    placeholder = numpy.zeros((1, len(columns)))
    transformer.fit(placeholder)
    input_features = [str(column) for column in columns]
    names = transformer.get_feature_names_out(input_features).tolist()
    exponents = [{column: int(power) for column, power in zip(columns, powers) if power > 0} for powers in transformer.powers_]
    return names, exponents


def _get_target_exponents(context: GuaranteeCalculationContext) -> dict[Any, int]:
    names, exponents = _get_monomials(context)
    if context.target_column not in names:
        raise KeyError(f"Column {context.target_column!r} is not part of the result")
    target_exponents = exponents[names.index(context.target_column)]
    return target_exponents


def _is_product_of_features(context: GuaranteeCalculationContext) -> bool:
    exponents = _get_target_exponents(context)
    is_product = len(exponents) > 1
    return is_product


def _power(value: Any, exponent: int) -> float:
    """Multiplies the value with itself like scikit-learn, which builds each degree from the previous one."""
    if isinstance(value, str):
        raise GuaranteeNotImplementedError("PolynomialFeatures requires numeric features")
    base = float(value)
    result = base
    for _ in range(exponent - 1):
        result = result * base
    return result
