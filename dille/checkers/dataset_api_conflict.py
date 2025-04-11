import astroid
import logging

from pylint.checkers import BaseChecker
from pylint.interfaces import UNDEFINED

from dille.checkers.data_context import DatasetTracker
from dille.util.astroid_utils import get_function_id_from_call
from dille.checkers.api_contracts.supported import get_supported_contracts
from dille.checkers.api_contracts.types import ContractStatus

# TODO: We could actively consider sklearn's pipelines somehow: https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)


MSG_KEY = "W5200"
DEFAULT_MESSAGE = (
    "Dataset API conflict",
    "data-api-conflict",
    "There is a conflict between the used API and the distribution of the inserted data.",
)
SPECIFIC_MESSAGE = "The input data of {func} violates {n} of the method's preconditions: {precons}."


class DatasetApiConflict(BaseChecker):
    name = "data-api-conflict"
    priority = -1
    msgs = {MSG_KEY: DEFAULT_MESSAGE}
    options = ()

    def __init__(self, linter):
        super().__init__(linter)
        self._data_context = DatasetTracker()
        self.__supported_contracts = get_supported_contracts()

    def visit_assign(self, assign_node: astroid.Assign) -> None:
        _ = self._data_context.add_dataset_from_assign(assign_node)

    def visit_call(self, call_node: astroid.Call) -> None:
        _ = self._handle_function_call(call_node)

    def visit_return(self, return_node: astroid.Return) -> None:
        self.add_message(self.name, node=return_node)

    def _handle_function_call(self, call_node: astroid.Call) -> ContractStatus:
        func_id = get_function_id_from_call(call_node)

        if func_id not in self.__supported_contracts:
            logger.warning(f"Unsupported function id for contracts '{func_id}'")
            return ContractStatus.UndefinedContract

        logger.info(f"Evaluating contract for '{func_id}'")

        func = self.__supported_contracts[func_id]
        contract_result, failed_preconditions = func(call_node, self._data_context)

        print(call_node)
        print(contract_result)

        if contract_result == ContractStatus.Failed:
            failed_precon_str = ", ".join([func.__name__ for func in failed_preconditions])
            specific_message = SPECIFIC_MESSAGE.format(
                func=func_id, n=len(failed_preconditions), precons=failed_precon_str
            )
            self.msgs[MSG_KEY] = (
                DEFAULT_MESSAGE[0],
                DEFAULT_MESSAGE[1],
                specific_message,
            )
            self.add_message(self.name, node=call_node, confidence=UNDEFINED)
            logger.info(specific_message)

        return contract_result
