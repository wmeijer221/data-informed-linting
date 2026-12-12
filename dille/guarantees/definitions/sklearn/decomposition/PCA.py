"""
Guarantees of `sklearn.decomposition.PCA`. Its components are labelled `pca0`, `pca1`, ..., as by
`get_feature_names_out()`. Only properties that hold for every principal component are derivable: the values of a
component are projections onto eigenvectors of the covariance matrix, which per-column properties do not describe.
"""

from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.shadow_properties.annotations import COLUMN_STATISTIC_TAG
from dille.guarantees.calculators.shadow_properties.registry import load_shadow_properties
from dille.guarantees.calculators.sklearn_util import get_constructor_kwargs, get_fitted_input, transformer_output_is_nd_array
from dille.guarantees.decorators import multi_guarantee, multi_non_derivable_guarantee
from dille.guarantees.definitions.sklearn.transformer_index import calculate_transformer_index_property
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import select_target_columns

_ENDPOINT = "sklearn.decomposition.PCA"
_TRANSFORM_ENDPOINTS = (f"{_ENDPOINT}.transform", f"{_ENDPOINT}.fit_transform")
_STRUCTURE_PROPERTIES = ("columns", "column_count", "shape")
_COMPONENT_PREFIX = "pca"
_SHADOW_PROPERTIES = load_shadow_properties()
# `hasna` and `is_parseable_to_numeric` hold for every component, and `mean` and `sum` are zero on the fitted data.
_DERIVABLE_STATISTICS = ("hasna", "is_parseable_to_numeric", "mean", "sum")
_NON_DERIVABLE_PROPERTIES = (
    *(
        name
        for name, prop in _SHADOW_PROPERTIES.items()
        if COLUMN_STATISTIC_TAG in prop.tags and name not in _DERIVABLE_STATISTICS
    ),
    "spearman",
    "kendall",
    "vif",
)


@multi_guarantee(
    guarantee_id="PCA-0001",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=_STRUCTURE_PROPERTIES,
    precondition=lambda context: _has_static_component_count(context),
)
def pca_structure(context: GuaranteeCalculationContext) -> Any:
    component_count = _get_component_count(context)
    if context.property_name == "column_count":
        return component_count
    columns = [f"{_COMPONENT_PREFIX}{index}" for index in range(component_count)]
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    data = _get_input(context)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.target_column is None:
        shape = (row_count, component_count)
        return shape
    # Raises a `KeyError` if the target column is not a component.
    select_target_columns(context, columns)
    # Mirrors the `shape` shadow property, which reports the shape of the requested column.
    shape = (row_count,)
    return shape


@multi_non_derivable_guarantee(
    guarantee_id="PCA-0002",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=_STRUCTURE_PROPERTIES,
    precondition=lambda context: not _has_static_component_count(context),
    reason="With a float or 'mle' n_components, the number of components depends on the eigenvalues of the fitted data",
)
def pca_structure_with_dynamic_component_count() -> None:
    """PCA keeps the components needed to explain a share of the variance, or the count that maximizes a likelihood."""


@multi_guarantee(
    guarantee_id="PCA-0003",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("row_count",),
)
def pca_row_count(context: GuaranteeCalculationContext) -> int:
    return inherit_property(context, data_parameter="X")


@multi_guarantee(
    guarantee_id="PCA-0004",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("hasna",),
)
def pca_hasna(context: GuaranteeCalculationContext) -> bool:
    """PCA rejects inputs with missing values, so its components never contain them."""
    # Missing values are rejected before fitting or transforming.
    return False


@multi_guarantee(
    guarantee_id="PCA-0005",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("dtype",),
)
def pca_dtype(context: GuaranteeCalculationContext) -> str:
    """PCA computes in float32 when its whole input is float32, and in float64 otherwise."""
    data = _get_input(context)
    columns = context.state.property_resolver.get_property(node=data, property="columns")
    dtype_names = set()
    for column in columns:
        column_dtype = context.state.property_resolver.get_property(node=data, property="dtype", column_name=column)
        dtype_names.add(str(column_dtype))
    is_float32 = dtype_names == {"float32"}
    dtype = "float32" if is_float32 else "float64"
    return dtype


@multi_guarantee(
    guarantee_id="PCA-0006",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("mean", "sum"),
)
def pca_centered_statistics(context: GuaranteeCalculationContext) -> float:
    """
    PCA centers the data it is fitted on, so every component of that data sums to zero. The components of other data
    are shifted by the projection of its mean difference, which depends on the eigenvectors.
    """
    endpoint = context.state.call_name_resolver.resolve(context.node)
    is_fit_transform = endpoint == f"{_ENDPOINT}.fit_transform"
    if is_fit_transform:
        # `fit_transform` centers its own input.
        return 0.0
    fitted_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT)
    data = _get_input(context)
    if not _refer_to_the_same_data(context, fitted_data, data):
        raise GuaranteeNotDerivableError(
            context, reason="The mean of components of data other than the fitted data depends on the eigenvectors"
        )
    # The transformed data is the data the estimator was fitted on, which it centers.
    return 0.0


@multi_non_derivable_guarantee(
    guarantee_id="PCA-0007",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=_NON_DERIVABLE_PROPERTIES,
    reason="Components are projections onto the eigenvectors of the covariance matrix (e.g., their variance is the "
    "explained variance), which depend on the joint distribution of all features",
)
def pca_component_statistics() -> None:
    """The statistics of a component depend on the full covariance structure of the fitted data."""


@multi_guarantee(
    guarantee_id="PCA-0008",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=("is_nd_array",),
)
def pca_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="PCA-0009",
    api_endpoints=_TRANSFORM_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def pca_index(context: GuaranteeCalculationContext) -> Any:
    """The index of the output follows from the configured output container (see `calculate_transformer_index_property`)."""
    index_property = calculate_transformer_index_property(context)
    return index_property


def _has_static_component_count(context: GuaranteeCalculationContext) -> bool:
    """Tests whether `n_components` is an integer or `None`, which fixes the number of components without fitting."""
    constructor_kwargs = get_constructor_kwargs(context)
    n_components = constructor_kwargs.get_const(keyword="n_components")
    is_static = n_components is None or (isinstance(n_components, int) and not isinstance(n_components, bool))
    return is_static


def _get_component_count(context: GuaranteeCalculationContext) -> int:
    """Without `n_components`, PCA keeps `min(n_samples, n_features)` components (one fewer with the arpack solver)."""
    constructor_kwargs = get_constructor_kwargs(context)
    n_components = constructor_kwargs.get_const(keyword="n_components")
    if n_components is not None:
        return n_components
    fitted_data = get_fitted_input(context, estimator_endpoint=_ENDPOINT)
    row_count, column_count = context.state.property_resolver.get_properties(
        node=fitted_data, properties=["row_count", "column_count"]
    )
    component_count = min(row_count, column_count)
    svd_solver = constructor_kwargs.get_const(keyword="svd_solver")
    if svd_solver == "arpack":
        component_count -= 1
    return component_count


def _get_input(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    return data


def _refer_to_the_same_data(context: GuaranteeCalculationContext, data: nodes.NodeNG, other: nodes.NodeNG) -> bool:
    """
    Tests whether two arguments refer to the same data. A name is a different node at every call that uses it, so names
    are compared by the assignment that they refer to (see `DataTracer.resolve_to_canonical_name_node`).
    """
    identities = list()
    for argument in (data, other):
        identity = argument
        if isinstance(argument, AstroidName):
            identity = context.state.data_tracer.resolve_to_canonical_name_node(argument)
        identities.append(identity)
    refer_to_the_same_data = identities[0] is identities[1]
    return refer_to_the_same_data
