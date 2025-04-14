import astroid

from dille.checkers.data_context import DatasetTracker
from dille.checkers.api_contracts.types import ContractResult

from dille.util.astroid_utils import build_kwargs
from dille.checkers.api_contracts.simple_rules import has_class_imbalance
from dille.checkers.api_contracts.util import extend_contract_results


def sklearn_rf_constructor(call_node: astroid.Call, context: DatasetTracker) -> ContractResult:
    # a = this.That()
    # a = this.That().another()
    # a = That()
    return [[], []]


def sklearn_rf_fit(call_node: astroid.Call, context: DatasetTracker) -> ContractResult:
    keys = ["X", "y", "sample_weight"]
    kwargs = build_kwargs(call_node, keys)

    # TODO: you can provide class weights in the constructor as well; if you do so, this check is not necessary.
    uses_sample_weight = "sample_weight" in call_node.kwargs
    target_df = kwargs["y"]
    df_props = context.get_properties_of(target_df)
    is_imbalanced = has_class_imbalance(df_props)
    correct_balance_consideration = uses_sample_weight == is_imbalanced
    contract_results = [[], []]
    contract_results = extend_contract_results(
        contract_results, correct_balance_consideration, has_class_imbalance)
    return contract_results
