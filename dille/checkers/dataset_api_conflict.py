import astroid
import logging

from pylint.checkers import BaseChecker
from pylint.interfaces import UNDEFINED

from dille.checkers.data_context import DatasetTracker
from dille.util.astroid_utils import get_function_id_from_call
from dille.checkers.api_contracts.supported import get_supported_contracts
# from dille.checkers.api_contracts.types import ContractStatus
from dille.checkers.api_contracts.rule import evaluate, RuleResult, RuleStatus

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
    """
    Base class for checking the Dataset API contract violations.
    Loads contacts associated with calling functions and checks if the data
    and parameters passed to the function satisfies the contract.
    """

    name = "data-api-conflict"
    priority = -1
    msgs = {}
    options = ()

    def __init__(self, linter):
        super().__init__(linter)
        self._data_context = DatasetTracker()
        self.__supported_contracts = get_supported_contracts()

    def visit_assign(self, assign_node: astroid.Assign) -> None:
        # TODO: This does not support anything beyond a regular assignment.
        _ = self._data_context.add_dataset_from_assign(assign_node)

    def visit_call(self, call_node: astroid.Call) -> None:
        _ = self._handle_function_call(call_node)

    def visit_return(self, return_node: astroid.Return) -> None:
        self.add_message(self.name, node=return_node)

    def _handle_function_call(self, call_node: astroid.Call) -> bool:
        func_id = get_function_id_from_call(call_node)

        if func_id not in self.__supported_contracts:
            logger.warning(
                f"Unsupported function id for contracts '{func_id}'")
            return False

        logger.info(f"Evaluating contract for '{func_id}'")
        rules = self.__supported_contracts[func_id]

        rule_results = [evaluate(rule, call_node, self._data_context)
                        for rule in rules]
        failed_results = [result for result in rule_results
                          if result.status == RuleStatus.Failed]

        logger.info(
            f"Violation of {len(failed_results)} rule(s) in '{func_id}'.")

        for failed_result in failed_results:
            self._report_failed_contract(call_node, failed_result)

        return True

    def _report_failed_contract(self, call_node: astroid.Call, failed_rule: RuleResult) -> None:
        # Handles failed cases.

        encoded_name = failed_rule.rule.rule_name.lower().replace(" ", "-")
        message = f"Violation in input data of '{failed_rule.rule.api}': {encoded_name} ({failed_rule.rule.id}) - {failed_rule.rule.description}."
        # TODO: Not sure if this violates any standard.
        specific_message = (
            failed_rule.rule.rule_name,
            encoded_name,
            message,
        )
        self.msgs[MSG_KEY] = specific_message
        # TODO: specify confidence level somehow. This is likely rule-dependent, so likely should be propagated to the specific functions.
        self.add_message(encoded_name, node=call_node, confidence=UNDEFINED)
