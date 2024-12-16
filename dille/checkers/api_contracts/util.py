from collections.abc import Sequence, Callable

from dille.checkers.dataset_api_conflict import DatasetTracker
from dille.checkers.api_contracts.types import ContractResult, ContractRule, ContractStatus


def evaluate_preconditions(
    preconditions: Sequence[ContractRule, ContractResult],
    dataset_name: str,
    context: DatasetTracker,
) -> ContractStatus:
    failed_preconditions = list()
    failed_preconditions = [
        passes_precond
        for passes_precond in preconditions
        if not passes_precond(context.get_properties_of(dataset_name))
    ]
    has_passed = ContractStatus.Passed if len(failed_preconditions) == 0 else ContractStatus.Failed
    return has_passed, failed_preconditions


def extend_contract_results(results: ContractResult, success: bool, precondition: Callable) -> ContractResult:
    status, failed = results
    if not success:
        status = ContractStatus.Failed
        failed = [*failed, precondition]
    return status, failed
