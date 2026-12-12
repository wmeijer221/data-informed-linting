"""
Guarantees of `sklearn.preprocessing.LabelEncoder`, which encodes labels as the positions of their classes among the
sorted classes of the fitted `y` (`fit_transform` and `transform`), and decodes such codes (`inverse_transform`).

NOTE: `spearman` is not supported for `transform` and `inverse_transform`. Their result is a single column, so its only
correlation is with itself, which is either perfect or undefined and therefore meaningless. Arguably, the encoded values
remain correlated with other features in some fashion; however, the codes follow the sorted order of the labels, which
need not be the order in which the labels relate to other features, so the ranks that Spearman correlations use are not
preserved.
"""

from typing import Any

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculators.index_lineage import INDEX_LINEAGE, INDEX_PROPERTIES, NoIndex
from dille.guarantees.calculators.sklearn_util import get_fitted_input, transformer_output_is_nd_array
from dille.guarantees.decorators import guarantee, multi_guarantee
from dille.guarantees.guarantee_not_implemented_error import GuaranteeNotImplementedError
from dille.guarantees.util import get_value_counts_dict

_ESTIMATOR = "sklearn.preprocessing.LabelEncoder"
_ENDPOINT = f"{_ESTIMATOR}.fit_transform"
_TRANSFORM = f"{_ESTIMATOR}.transform"
_INVERSE_TRANSFORM = f"{_ESTIMATOR}.inverse_transform"


@guarantee(
    guarantee_id="LE-0001",
    api_endpoint=_ENDPOINT,
    applies_to=("hasna",),
)
def label_encoder_hasna(context: GuaranteeCalculationContext) -> bool:
    return False


@guarantee(
    guarantee_id="LE-0002",
    api_endpoint=_ENDPOINT,
    applies_to=("*",),
    applies_not_to=("hasna", "is_nd_array", *INDEX_PROPERTIES),
)
def label_encoder_inherited_properties(context: GuaranteeCalculationContext) -> Any:
    return inherit_property(context, data_parameter="y")


@guarantee(
    guarantee_id="LE-0003",
    api_endpoint=_ENDPOINT,
    applies_to=("is_nd_array",),
)
def label_encoder_is_nd_array(context: GuaranteeCalculationContext) -> bool:
    return transformer_output_is_nd_array(context)


@multi_guarantee(
    guarantee_id="LE-0004",
    api_endpoints=(_TRANSFORM, _INVERSE_TRANSFORM),
    applies_to=("columns", "column_count", "row_count", "shape"),
)
def label_encoder_structure(context: GuaranteeCalculationContext) -> Any:
    """The labels are encoded (or decoded) one by one, so the result has the shape of `y`."""
    return inherit_property(context, data_parameter="y")


@multi_guarantee(
    guarantee_id="LE-0005",
    api_endpoints=(_TRANSFORM,),
    applies_to=("nunique", "hasna", "value_counts"),
)
def label_encoder_transform_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    The codes are the positions of the labels among the sorted classes of the fitted `y`, in which a missing value is a
    class of its own (sorted last). Encoding is therefore bijective and order-preserving: every distinct label,
    including a missing one, gets its own code, and no code is missing (mirroring LE-0001).
    """
    labels = _get_labels(context)
    nunique, hasna = context.state.property_resolver.get_properties(
        node=labels, properties=["nunique", "hasna"], column_name=context.target_column
    )
    code_count = nunique + (1 if hasna else 0)
    match context.property_name:
        case "nunique":
            prop = code_count
        case "hasna":
            # Every label, including a missing one, is encoded as a code.
            return False
        case _:
            prop = _encode_value_counts(context, labels=labels)
    return prop


@multi_guarantee(
    guarantee_id="LE-0006",
    api_endpoints=(_INVERSE_TRANSFORM,),
    applies_to=("nunique", "hasna"),
)
def label_encoder_inverse_transform_statistics(context: GuaranteeCalculationContext) -> Any:
    """
    Decoding maps every code to its class bijectively and in sorted order. A code decodes to a missing value only if the
    fitted `y` had missing values, whose class is sorted last.
    """
    codes = _get_labels(context)
    code_counts = get_value_counts_dict(context, node=codes, column=context.target_column)
    fit_labels = get_fitted_input(context, estimator_endpoint=_ESTIMATOR, data_parameter="y")
    fit_nunique = context.state.property_resolver.get_property(node=fit_labels, property="nunique", with_any_column=True)
    fit_hasna = context.state.property_resolver.get_property(node=fit_labels, property="hasna", with_any_column=True)
    # The class of missing values is sorted after the `fit_nunique` other classes.
    decodes_missing_values = fit_hasna and fit_nunique in code_counts
    present_count = len(code_counts) - (1 if decodes_missing_values else 0)
    if context.property_name == "nunique":
        return present_count
    return decodes_missing_values


@multi_guarantee(
    guarantee_id="LE-0007",
    api_endpoints=(_ENDPOINT, _TRANSFORM, _INVERSE_TRANSFORM),
    applies_to=(INDEX_LINEAGE,),
)
def label_encoder_index(context: GuaranteeCalculationContext) -> NoIndex:
    """The encoded (or decoded) labels are an array, which has no index; `set_output` does not apply to them."""
    lineage = NoIndex()
    return lineage


def _encode_value_counts(context: GuaranteeCalculationContext, *, labels: nodes.NodeNG) -> dict[int, int]:
    """
    Every label is counted under its code, the position of its class among the sorted classes of the fitted `y`
    (`numpy.unique` order, with a missing value as the last class).
    """
    fit_labels = get_fitted_input(context, estimator_endpoint=_ESTIMATOR, data_parameter="y")
    fit_value_counts = context.state.property_resolver.get_property(
        node=fit_labels, property="value_counts", with_any_column=True
    )
    fit_counts = dict(fit_value_counts)
    try:
        classes = sorted(fit_counts)
    except TypeError as ex:
        raise GuaranteeNotImplementedError("The classes cannot be ordered like numpy.unique orders them") from ex
    codes = {label: code for code, label in enumerate(classes)}
    label_counts = get_value_counts_dict(context, node=labels, column=context.target_column)
    row_count = context.state.property_resolver.get_property(node=labels, property="row_count")
    missing_count = row_count - sum(label_counts.values())
    unknown_labels = [label for label in label_counts if label not in codes]
    if len(unknown_labels) > 0:
        raise ValueError(f"y contains previously unseen labels: {unknown_labels!r}")
    code_counts = {codes[label]: count for label, count in label_counts.items()}
    if missing_count > 0:
        # The class of missing values is sorted after every other class.
        code_counts[len(classes)] = missing_count
    sorted_counts = sorted(code_counts.items(), key=lambda item: item[1], reverse=True)
    value_counts = dict(sorted_counts)
    return value_counts


def _get_labels(context: GuaranteeCalculationContext) -> nodes.NodeNG:
    kwargs = context.state.node_kwarg_resolver.get(context.node)
    labels = kwargs.get_node(keyword="y", node_type=nodes.NodeNG)
    return labels
