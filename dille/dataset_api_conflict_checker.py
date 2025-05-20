from dataclasses import dataclass
import logging
from pathlib import Path

import astroid
from pylint.checkers import BaseChecker
from pylint.interfaces import UNDEFINED

from dille.guarantees.evaluator import GuaranteeEvaluator
from dille.rules.evaluation import evaluate, EvaluationContext, RuleResult, EvaluationStatus
from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule
from dille.tracing.data_tracing.data_tracer import DataTracer
from dille.tracing.data_tracing.serialization.data_trace_storing import save_data_state_to_file
from dille.tracing.call_tracing.object_call_tracer import ObjectCallTracer
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.json_directory_reader import JsonDirectoryReader
from dille.util.pylint_id_counter import PylintIDCounter


# TODO: We could actively consider sklearn's pipelines somehow:
# https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline
# it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)

RULE_ID_FORMAT = "dille-{id}-{name}"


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


class DatasetApiConflictChecker(BaseChecker):
    """
    General checker interface that is responsible for propagating checker interface methods
    (i.e., visiting a specific AST node) to control logic. This includes tracing method
    calls, dataset properties, evaluating rules, and evaluating API guarantees.
    """

    # TODO: We probably want to separate BaseChecker interface methods and control logic into different classes (MVC-like).

    name = "data-api-conflict"
    priority = -1
    msgs = {}
    options = ()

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
        # NOTE: `super` MUST be called after our initialization as it caches `msgs` etc.
        # This means we have to set those properly upfront and cannot update them afterwards.
        super().__init__(linter)

    def _set_rules_as_msgs(self):
        counter = PylintIDCounter(id_type="W", id_number=5200)
        msgs = dict()
        for _, method_rules in self._rules.items():
            for rule in method_rules:
                key = counter.get_next()
                msgs[key] = (
                    # Entry name
                    rule.rule_name,
                    # Entry ID (we use this to reference the entry)
                    self._rule_to_msg_key(rule),
                    # Entry message
                    f"{rule.api}.{rule.endpoint}: {rule.description}",
                )
        self.msgs = msgs

    def _rule_to_msg_key(self, rule: Rule) -> str:
        encoded_name = RULE_ID_FORMAT.format(id=rule.id, name=rule.rule_name)
        encoded_name = encoded_name.lower().replace(" ", "-")
        return encoded_name

    def close(self):
        super().close()
        if self._config.store_final_state:
            store_path = save_data_state_to_file(self._data_context, self._config.data_state_storage_path)
            logger.info(f"Stored final data state at '{store_path}'")

    def visit_assign(self, assign_node: astroid.Assign) -> None:
        # TODO: This does not support anything beyond a regular assignment (i.e., no strong typed or wallrus, etc.).
        _ = self._data_context.add_dataset_from(assign_node)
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

    def _evaluate_rules_on(self, call_node: astroid.Call) -> bool:
        """
        Loads rules relevant to the provided call node and evaluates them.
        Returns true when rules could be loaded and evaluated (this is not
        indicative of whether they were met or not, just whether they were
        evaluated).
        """
        # TODO: calls on objects (i.e., not libraries) get weird compound IDs.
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
        # TODO: specify confidence level somehow. This is likely
        # rule-dependent, so likely should be propagated to the
        # specific functions.
        encoded_name = self._rule_to_msg_key(failed_rule.rule)
        self.add_message(encoded_name, node=call_node, confidence=UNDEFINED)
