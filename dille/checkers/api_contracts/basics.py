from dille.checkers.api_contracts.rule import EvaluationContext
from dille.checkers.properties.supported import PropertyKey
from dille.checkers.properties.dataset_properties import DatasetProperties
from dille.util.astroid_utils import build_kwargs

# TODO: There's lots of boilerplate in these methods (loading properties from data etc.)
# This should be minimized somehow.


def get_my_properties(context: EvaluationContext, key) -> DatasetProperties:
    kwargs = build_kwargs(context.evaluated_ast_node,
                          context.rule.parameter_keys)
    labels_name = kwargs[key]
    properties = context.dataset_tracker.get_properties_of(labels_name)
    return properties


def no_multiclass_support(context: EvaluationContext) -> bool:
    """This rule fails if the the algorithms predicts a multiclass feature."""
    label_key = context.rule.variables['labels']
    properties = get_my_properties(context, label_key)
    unique_classes = properties[PropertyKey.Unique]
    is_multiclass = len(unique_classes) > 2
    return not is_multiclass


def no_multi_output_support(context: EvaluationContext) -> bool:
    return True


def no_missing_data(context: EvaluationContext) -> bool:
    """This rule fails if the dataset has NaN in any of its columns."""
    label_key = context.rule.variables['dataset']
    properties = get_my_properties(context, label_key)
    # NOTE: This is only a limited means to test missing data.
    # What about poorly imputed data (e.g., when it's 0 or "")
    has_missing_data = properties[PropertyKey.HasNa]
    return not has_missing_data


def no_high_cardinality(context: EvaluationContext) -> bool:
    return True


def no_class_imbalance(context: EvaluationContext) -> bool:
    return True


def no_unequal_scales(context: EvaluationContext) -> bool:
    return True


def predict_data_cannot_be_sparse_when_fit_data_is_dense(context: EvaluationContext) -> bool:
    return True
