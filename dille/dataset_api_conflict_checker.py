from dataclasses import dataclass
import logging
from pathlib import Path

import astroid
from pylint.checkers import BaseChecker
from pylint.interfaces import UNDEFINED

from dille.rules.evaluation import evaluate, EvaluationContext, RuleResult, EvaluationStatus
from dille.rules.loading import RuleLoader
from dille.tracing.data_tracer import DataTracer
from dille.tracing.data_trace_storing import save_data_state_to_file
from dille.tracing.object_call_tracer import ObjectCallTracer
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.json_directory_reader import JsonDirectoryReader
from dille.guarantees.evaluator import GuaranteeEvaluator

# TODO: We could actively consider sklearn's pipelines somehow:
# https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline
# it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetApiConflictCheckerConfig:
    data_backend: str = "rapid_csv"
    store_final_state: bool = False
    store_intermediary_results: bool = False

    data_state_storage_path: Path = Path(__file__).parent.parent.joinpath("data").joinpath("state_storage")
    precomputed_properties_path: Path | None = None
    rule_definition_path: Path = Path(__file__).parent.joinpath("rules").joinpath("definitions")
    guarantee_definition_path: Path = Path(__file__).parent.joinpath("guarantees").joinpath("definitions")

    def __post_init__(self):
        if self.data_backend == "precomputed":
            assert self.precomputed_properties_path is not None


MSG_KEY = "W5200"
# MSG_KEY = "W5200"


class DatasetApiConflictChecker(BaseChecker):
    """
    General checker interface that is responsible for propagating checker interface methods
    (i.e., visiting a specific AST node) to control logic. This includes tracing method
    calls, dataset properties, evaluating rules, and evaluating API guarantees.
    """

    # TODO: We probably want to separate BaseChecker interface methods and control logic into different classes (MVC-like).

    pretty_name = "Data API Conflict"
    name = "data-api-conflict"
    priority = -1
    msgs = {
        MSG_KEY: (
            "Data API Conflict",
            "data-api-conflict",
            "The input data and the used API are misaligned.",
        ),
    }
    options = ()  # If you have config options, define them here

    def __init__(self, linter, config: DatasetApiConflictCheckerConfig | None = None):
        self._config = config if config else DatasetApiConflictCheckerConfig()

        self._data_context = DataTracer(self._config.data_backend, self._config.precomputed_properties_path)
        self._call_tracer = ObjectCallTracer()

        # TODO: Build the directory reader somewhere else and make it configurable.
        rule_reader = JsonDirectoryReader(self._config.rule_definition_path)
        self._rules = RuleLoader(rule_reader).load_per_api_endpoint()

        guarantee_reader = JsonDirectoryReader(self._config.guarantee_definition_path)
        self._guarantee_evaluator = GuaranteeEvaluator(guarantee_reader, self._data_context, self._call_tracer)

        self._set_rules_as_msgs()
        super().__init__(linter)

    def _set_rules_as_msgs(self):
        msgs = dict()
        names = set()
        msg_key_base = MSG_KEY[0]
        msg_key_counter = int(MSG_KEY[1:])
        for _, method_rules in self._rules.items():
            for rule in method_rules:
                key = f"{msg_key_base}{msg_key_counter}"
                msg_key_counter += 1
                # key = f'{MSG_KEY}-{rule.id}'
                name = rule.rule_name
                encoded_name = rule.rule_name.lower().replace(" ", "-")
                original = encoded_name
                # TODO: We must find a better way to deal with duplicates (this is due to inheritance)
                # TODO: Some of the rules don't represent the thing they test; e.g., `data-has-equal-ranges` is triggered when the data doesn't have equal ranges.
                count = 1
                while encoded_name in names:
                    encoded_name = f"{original}-{count}"
                    count += 1
                message = rule.description
                entry = (name, encoded_name, message)
                msgs[key] = entry
                names.add(encoded_name)
        self.msgs = msgs

    def close(self):
        super().close()
        if self._config.store_final_state:
            store_path = save_data_state_to_file(self._data_context, self._config.data_state_storage_path)
            logger.info(f"Stored final data state at '{store_path}'")

    def visit_assign(self, assign_node: astroid.Assign) -> None:
        # TODO: This does not support anything beyond a regular assignment (i.e., no strong typed or wallrus, etc.).
        _ = self._data_context.add_dataset_from_assign(assign_node)
        _ = self._guarantee_evaluator.apply_guarantees_to_return_of(assign_node)

        # TODO: This also does not support anything beyond a regular assignment.
        added_trace = self._call_tracer.add_new_object(assign_node)
        if not added_trace:
            logger.warning(f"Could not add call to trace: {assign_node}")

    def visit_call(self, call_node):
        _ = self._evaluate_rules_on(call_node)
        _ = self._guarantee_evaluator.apply_guarantees_on_operands_of(call_node)
        self._call_tracer.add_new_call(call_node)

    def visit_expr(self, expr_node: astroid.Expr) -> None:
        if isinstance(expr_node.value, astroid.Call):
            self.visit_call(expr_node.value)

    def visit_return(self, return_node: astroid.Return) -> None:
        self.add_message(self.name, node=return_node)

    def _evaluate_rules_on(self, call_node: astroid.Call) -> bool:
        """
        Loads rules relevant to the provided call node and evaluates them.
        Returns true when rules could be loaded and evaluated (this is not
        indicative of whether they were met or not, just whether they were
        evaluated).
        """
        func_id = get_function_id_from_call(call_node)

        if func_id not in self._rules:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            return False

        logger.info(f"Evaluating contract for '{func_id}'")
        rules = self._rules[func_id]

        eval_contexts = (EvaluationContext(rule, call_node, self._data_context, self._call_tracer) for rule in rules)
        rule_results = (evaluate(context) for context in eval_contexts)
        failed_results = [result for result in rule_results if result.status == EvaluationStatus.Failed]

        logger.info(f"Violation of {len(failed_results)} rule(s) in '{func_id}'.")

        for failed_result in failed_results:
            self._report_failed_contract(call_node, failed_result)

        return True

    def _report_failed_contract(self, call_node: astroid.Call, failed_rule: RuleResult) -> None:
        # Handles failed cases.

        encoded_name = failed_rule.rule.rule_name.lower().replace(" ", "-")
        message = "Violation in input data of '{}': {} ({}) - {}.".format(
            failed_rule.rule.api, encoded_name, failed_rule.rule.id, failed_rule.rule.description
        )
        # TODO: Not sure if this violates any standard.
        new_key = f"{MSG_KEY}-{self.name}"
        specific_message = (
            failed_rule.rule.rule_name,
            encoded_name,
            message,
        )
        # TODO: Overwritting this all the time is an anti-pattern, we need a better system for this.
        # self.msgs["W5200"] = specific_message
        self.msgs[new_key] = specific_message
        # TODO: specify confidence level somehow. This is likely
        # rule-dependent, so likely should be propagated to the
        # specific functions.
        self.add_message(encoded_name, node=call_node, confidence=UNDEFINED)
