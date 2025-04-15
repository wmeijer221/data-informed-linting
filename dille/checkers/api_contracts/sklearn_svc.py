"""
Implements the supported contracts for the sklearn.svc library.
"""

import astroid

from dille.checkers.data_context import DatasetTracker
from dille.checkers.api_contracts.rule import EvaluationContext
from dille.checkers.api_contracts.simple_evaluators import scale_is_equal, range_is_equal, has_class_imbalance
from dille.util.astroid_utils import build_kwargs


# TODO: A lot of these rules can be directly translated to: SVC, NuSVC, SVR, NuSVR, LinearSVC, LinearSVR and OneClassSVM
# TODO: There is a complexity consideration for SVC: https://scikit-learn.org/1.5/modules/svm.html#complexity

# TODO: There's quite a bit of boilerplate here. See if we can clean this up
# using e.g., a decorator + some specification in the json rule.

# def sklearn_svm_SVC_fit_range(call_node: astroid.Call, context: DatasetTracker, *_, **__) -> bool:
#     keys = ["X", "y", "sample_weight"]
#     kwargs = build_kwargs(call_node, keys)
#     dataset = kwargs["X"]
#     properties = context.get_properties_of(dataset)
#     is_equally_ranged = range_is_equal(properties)
#     return is_equally_ranged


# def sklearn_svm_SVC_fit_scale(call_node: astroid.Call, context: DatasetTracker, *_, **__) -> bool:
#     keys = ["X", "y", "sample_weight"]
#     kwargs = build_kwargs(call_node, keys)
#     dataset = kwargs["X"]
#     properties = context.get_properties_of(dataset)
#     is_equally_scaled = scale_is_equal(properties)
#     return is_equally_scaled


# def sklearn_svm_SVC_fit_class_imbalance(call_node: astroid.Call, context: DatasetTracker, *_, **__) -> bool:
#     keys = ["X", "y", "sample_weight"]
#     kwargs = build_kwargs(call_node, keys)
#     uses_sample_weight = "sample_weight" in kwargs
#     target_df = kwargs["y"]
#     df_props = context.get_properties_of(target_df)
#     is_imbalanced = has_class_imbalance(df_props)
#     correct_balance_consideration = uses_sample_weight == is_imbalanced
#     return correct_balance_consideration


def sklearn_svm_SVC_fit_multiclass_ovr(context: EvaluationContext) -> bool:
    return True


def high_dimensionality_requires_linear_kernel(context: EvaluationContext) -> bool:
    return True


def increase_cache_size(context: EvaluationContext) -> bool:
    return True


def require_square_matrix(context: EvaluationContext) -> bool:
    return True
