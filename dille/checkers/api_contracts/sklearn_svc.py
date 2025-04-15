"""
Implements the supported contracts for the sklearn.svc library.
"""

from dille.checkers.api_contracts.rule import EvaluationContext


# TODO: A lot of these rules can be directly translated to: SVC, NuSVC, SVR, NuSVR, LinearSVC, LinearSVR and OneClassSVM

def sklearn_svm_SVC_fit_multiclass_ovr(context: EvaluationContext) -> bool:
    # TODO: implement this once we have support for evaluating constructor arguments.
    return True


def high_dimensionality_requires_linear_kernel(context: EvaluationContext) -> bool:
    # TODO: implement this once we have support for evaluating constructor arguments.
    return True


def increase_cache_size(context: EvaluationContext) -> bool:
    # TODO: implement this once we have support for evaluating constructor arguments.
    return True


def require_square_matrix(context: EvaluationContext) -> bool:
    # TODO: implement this once we have support for evaluating constructor arguments.
    return True
