"""Guarantees of `DataFrame.dropna`, which removes the rows with missing values."""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_PROPERTIES
from dille.guarantees.calculators.index_lineage_helpers import (
    fresh_index_property,
    inherit_index_property,
    subset_index_property,
)
from dille.guarantees.decorators import multi_guarantee
from dille.guarantees.definitions.pandas.core.frame.DataFrame.util import (
    get_dataframe_axis,
    get_method_endpoints,
    get_self,
    get_subset_columns,
    ignores_index,
)
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.non_derivable_guarantee import GuaranteeNotDerivableError
from dille.guarantees.util import get_value_counts_dict

_DROPNA_ENDPOINTS = get_method_endpoints(method="dropna")
_ROW_AXES = (0, "index", "rows")
# `dtype` is structural, as pandas does not downcast a column after removing its missing values.
_STRUCTURE_PROPERTIES = ("columns", "column_count", "dtype")


@multi_guarantee(
    guarantee_id="DF-0008",
    api_endpoints=_DROPNA_ENDPOINTS,
    applies_to=("hasna",),
)
def dataframe_dropna_hasna(context: GuaranteeCalculationContext) -> bool:
    """
    Rows with a missing value in any of the considered columns (`subset`, or all columns) are removed. Columns that
    are not considered only lose their missing values if they had none, or keep them if no rows are removed.
    """
    df_self = _get_validated_self(context)
    subset = get_subset_columns(context, df_self=df_self)
    if context.target_column in subset:
        # Every row with a missing value in this column is removed.
        return False
    hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=context.target_column)
    if not hasna:
        # Removing rows cannot introduce missing values.
        return False
    missing_columns = _get_missing_columns(context, df_self=df_self, subset=subset)
    if len(missing_columns) > 0:
        raise GuaranteeNotDerivableError(
            context,
            reason="Which missing values of a column outside the subset remain depends on the rows they share with the "
            "missing values of the subset",
        )
    # No rows are removed, so the missing values of this column remain.
    return True


@multi_guarantee(
    guarantee_id="DF-0009",
    api_endpoints=_DROPNA_ENDPOINTS,
    applies_to=(
        *_STRUCTURE_PROPERTIES,
        "l2_norm",
        "min",
        "max",
        "spearman",
        "pearson",
        "kendall",
        "variance",
        "nunique",
        "value_counts",
    ),
)
def dataframe_dropna_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    """
    The column structure is unchanged. The statistics of a column are unchanged when no rows are removed, or when
    only that column has missing values: its statistics exclude missing values, and its correlations are calculated
    over pairwise non-missing rows. Otherwise, an unknown subset of the column's values is removed.
    """
    df_self = _get_validated_self(context)
    subset = get_subset_columns(context, df_self=df_self)
    is_structure_property = context.property_name in _STRUCTURE_PROPERTIES
    if not is_structure_property:
        missing_columns = _get_missing_columns(context, df_self=df_self, subset=subset)
        if len(missing_columns) > 0 and missing_columns != [context.target_column]:
            raise GuaranteeNotDerivableError(
                context,
                reason="Which values of this column remain depends on the rows it shares with the missing values of other "
                "columns",
            )
    prop = inherit_property(context, data_parameter="self")
    return prop


@multi_guarantee(
    guarantee_id="DF-0012",
    api_endpoints=_DROPNA_ENDPOINTS,
    applies_to=("row_count", "shape"),
)
def dataframe_dropna_rows(context: GuaranteeCalculationContext) -> Any:
    """
    Calculates the `row_count` or `shape` after removing rows with missing values. This is only derivable when at most
    one considered column has missing values, as the missing values of several columns may share rows.
    """
    df_self = _get_validated_self(context)
    subset = get_subset_columns(context, df_self=df_self)
    missing_columns = _get_missing_columns(context, df_self=df_self, subset=subset)
    prop = inherit_property(context, data_parameter="self")
    if len(missing_columns) == 0:
        return prop
    if len(missing_columns) > 1:
        raise GuaranteeNotDerivableError(context, reason="The missing values of several columns may share rows")
    # Exactly the rows in which the only column with missing values has a value are kept.
    missing_column = missing_columns[0]
    value_counts = get_value_counts_dict(context, node=df_self, column=missing_column)
    row_count = sum(value_counts.values())
    if context.property_name == "row_count":
        return row_count
    shape = (row_count, *prop[1:])
    return shape


@multi_guarantee(
    guarantee_id="DF-0086",
    api_endpoints=_DROPNA_ENDPOINTS,
    applies_to=INDEX_PROPERTIES,
)
def dataframe_dropna_index(context: GuaranteeCalculationContext) -> Any:
    """
    Removing the rows with missing values keeps a subset of the rows with their index entries; removing columns
    (`axis=1`) keeps every row. `ignore_index` replaces the index by a default index along either axis.
    """
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    df_self = get_self(context)
    if ignores_index(kwargs):
        index_property = fresh_index_property(context)
        return index_property
    if get_dataframe_axis(kwargs) == 1:
        index_property = inherit_index_property(context, data=df_self)
        return index_property
    index_property = subset_index_property(context, data=df_self)
    return index_property


def _get_validated_self(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    axis = kwargs.get_const(keyword="axis")
    if axis not in _ROW_AXES:
        raise GuaranteeNotImplementedError("dropna guarantees only support removing rows")
    has_default_thresh = kwargs.is_default_kwarg(keyword="thresh")
    if not has_default_thresh:
        raise GuaranteeNotImplementedError("dropna guarantees do not support thresh")
    has_default_how = kwargs.is_default_kwarg(keyword="how")
    if not has_default_how:
        how = kwargs.get_const(keyword="how")
        if how != "any":
            raise GuaranteeNotImplementedError("dropna guarantees only support how='any'")
    df_self = kwargs.get_node(keyword="self")
    if not isinstance(df_self, nodes.NodeNG):
        raise TypeError("df_self must be astroid.nodes.NodeNG")
    return df_self


def _get_missing_columns(context: GuaranteeCalculationContext, *, df_self: nodes.NodeNG, subset: list[Any]) -> list[Any]:
    missing_columns = list()
    for column in subset:
        hasna = context.state.property_resolver.get_property(node=df_self, property="hasna", column_name=column)
        if hasna:
            missing_columns.append(column)
    return missing_columns
