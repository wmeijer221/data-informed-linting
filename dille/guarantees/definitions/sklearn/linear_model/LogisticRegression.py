"""
Guarantees of `sklearn.linear_model.LogisticRegression.predict_proba`, which returns one probability column per class
of the labels the model was fitted on. Like a DataFrame of the resulting array, the columns are labelled by position.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, NoIndex
from dille.guarantees.calculators.sklearn_util import get_fitted_input
from dille.guarantees.decorators import guarantee, multi_guarantee, non_derivable_guarantee
from dille.guarantees.util import select_target_columns

_ESTIMATOR = "sklearn.linear_model.LogisticRegression"
_ENDPOINT = f"{_ESTIMATOR}.predict_proba"


@guarantee(
    guarantee_id="LOG-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def logistic_regression_probability_structure(context: GuaranteeCalculationContext) -> Any:
    """There is one column per class of the fitted `y` (also two for a binary target), and one row per sample."""
    fitted_labels = get_fitted_input(context, estimator_endpoint=_ESTIMATOR, data_parameter="y")
    class_count = context.state.property_resolver.get_property(node=fitted_labels, property="nunique", with_any_column=True)
    columns = list(range(class_count))
    if context.property_name == "columns":
        target_columns = select_target_columns(context, columns)
        return target_columns
    if context.property_name == "column_count":
        return class_count
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    data = kwargs.get_node(keyword="X", node_type=nodes.NodeNG)
    row_count = context.state.property_resolver.get_property(node=data, property="row_count")
    if context.property_name == "row_count":
        return row_count
    select_target_columns(context, columns)
    shape = (row_count, class_count) if context.target_column is None else (row_count,)
    return shape


@guarantee(
    guarantee_id="LOG-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
)
def logistic_regression_probability_hasna(context: GuaranteeCalculationContext) -> bool:
    """LogisticRegression rejects missing values."""
    # Missing values are rejected before predicting.
    return False


@non_derivable_guarantee(
    guarantee_id="LOG-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("nunique", "spearman"),
    reason="The probabilities depend on the fitted coefficients",
)
def logistic_regression_probability_statistics() -> None:
    """The coefficients are learned from the joint distribution of the features and the labels."""


@multi_guarantee(
    guarantee_id="LOG-0004",
    api_endpoints=(_ENDPOINT,),
    applies_to=(INDEX_LINEAGE,),
)
def logistic_regression_predict_proba_index(context: GuaranteeCalculationContext) -> NoIndex:
    """The predicted probabilities are an array, which has no index."""
    lineage = NoIndex()
    return lineage
