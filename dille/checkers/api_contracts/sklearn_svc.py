"""
Implements the supported contracts for the sklearn.svc library.
"""

import astroid

from dille.checkers.data_context import DatasetTracker
from dille.checkers.api_contracts.simple_rules import scale_is_equal, range_is_equal, has_class_imbalance
from dille.checkers.api_contracts.util import evaluate_preconditions, extend_contract_results
from dille.util.astroid_utils import build_kwargs
from dille.checkers.api_contracts.types import ContractResult

# TODO: A lot of these rules can be directly translated to: SVC, NuSVC, SVR, NuSVR, LinearSVC, LinearSVR and OneClassSVM
# TODO: There is a complexity consideration for SVC: https://scikit-learn.org/1.5/modules/svm.html#complexity


def sklearn_svm_SVC_fit(call_node: astroid.Call, context: DatasetTracker) -> ContractResult:
    # TODO: There has to be a better way than this. This is unmaintainable.
    keys = ["X", "y", "sample_weight"]
    kwargs = build_kwargs(call_node, keys)
    dataset_name = kwargs["X"]
    preconditions = [range_is_equal, scale_is_equal]
    contract_results = evaluate_preconditions(preconditions, dataset_name, context)

    # TODO: you can provide class weights in the constructor as well; if you do so, this check is not necessary.
    uses_sample_weight = "sample_weight" in call_node.kwargs
    target_df = kwargs["y"]
    df_props = context.get_properties_of(target_df)
    is_imbalanced = has_class_imbalance(df_props)
    correct_balance_consideration = uses_sample_weight == is_imbalanced
    contract_results = extend_contract_results(contract_results, correct_balance_consideration, has_class_imbalance)

    return contract_results
