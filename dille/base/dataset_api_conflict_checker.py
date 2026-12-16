import logging

import astroid.nodes as nodes
from pylint.checkers import BaseChecker

from dille.ast_transformation.source_map import find_original_span
from dille.astroid_tools.call_name_resolver import CallNameResolver
from dille.astroid_tools.kwargs.node_kwarg_resolver import NodeKwargResolver
from dille.base.checker_state import CheckerState
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.precomputed.writer import PrecomputeWriter
from dille.exceptions.safe import safe, set_write_error_log
from dille.guarantees.calculator import GuaranteeCalculator
from dille.guarantees.calculators.shadow import reset_property_calculator
from dille.guarantees.guarantee_registry import GuaranteeRegistry
from dille.rules.evaluator import RuleEvaluator
from dille.rules.rule import Rule
from dille.rules.rule_result import RuleResult
from dille.rules.rule_registry import RuleRegistry
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver
from dille.util.invocation_counter import InvocationCounter
from dille.util.pylint_id_counter import PylintIDCounter

# TODO: We could actively consider sklearn's pipelines somehow:
# https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline
# it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)

RULE_ID_FORMAT = "dille-{id}-{name}"


class DatasetApiConflictChecker(BaseChecker):
    """
    General checker interface that is responsible for propagating checker interface methods
    (i.e., visiting a specific AST node) to control logic. This includes tracing method
    calls, dataset properties, evaluating rules, and evaluating API guarantees.
    """

    # TODO: Separate the BaseChecker interface methods from the control logic, node transformation, and state
    # management (#106).

    name = "data-api-conflict"
    priority = -1
    msgs = dict()
    options = tuple()

    def __init__(self, linter, config: DatasetApiConflictCheckerConfig | None = None):
        # TODO: The analysis state is never reset between modules, so the traces of earlier files leak into later ones
        # when one run analyses several files (#87).
        self._state = CheckerState()
        state = self._state

        state.config = config if config else DatasetApiConflictCheckerConfig()
        # The `safe` decorator's state is global, so the checker's configuration applies to all `safe` calls.
        set_write_error_log(write_error_log=state.config.write_safe_error_logs)
        state.invocation_counter = InvocationCounter()

        state.data_tracer = DataTracer()
        state.call_tracer = CallTracer(state)

        state.call_name_resolver = CallNameResolver(state)
        state.node_kwarg_resolver = NodeKwargResolver(state)

        state.guarantee_registry = GuaranteeRegistry()
        state.guarantee_registry.discover_many_packages(state.config.guarantee_definition_packages)
        state.guarantee_calculator = GuaranteeCalculator(state)

        state.property_resolver = PropertyResolver(state)

        state.rule_registry = RuleRegistry()
        state.rule_registry.discover_many_packages(state.config.rule_definition_packages)
        self._rule_evaluator = RuleEvaluator(state)
        self.refresh_registries()

        # # NOTE: `super` MUST be called after our initialization as it caches `msgs` etc.
        # # This means we have to set those properly upfront and cannot update them afterwards.
        super().__init__(linter)

    @property
    def state(self) -> CheckerState:
        return self._state

    def refresh_registries(self) -> None:
        """Apply configured filters and rebuild checker metadata after injection."""
        self._state.guarantee_registry.prune(
            include_prefixes=self._state.config.guarantee_include_prefixes,
            include_tags=self._state.config.guarantee_include_tags,
            exclude_tags=self._state.config.guarantee_exclude_tags,
        )
        self._state.rule_registry.prune(
            include_prefixes=self._state.config.rule_include_prefixes,
            include_tags=self._state.config.rule_include_tags,
            exclude_tags=self._state.config.rule_exclude_tags,
        )
        self._register_rules()
        alias_endpoint_sources = [
            entry.api_endpoint for entry in (*self._state.rule_registry.all(), *self._state.guarantee_registry.all())
        ]
        self._state.call_name_resolver.set_aliases(alias_endpoint_sources)

    def check_consistency(self) -> None:
        """
        We overwrite this method from the BaseChecker because the base implementation
        assumes the prefix of the message ID is the same; i.e., if we use W52xx, then
        all rules must start with W52, meaning we can have at most 100 rules. We have
        400+ rules, so it's impossible to meet this assumption. Hence why we disabled
        check_consistency.
        """
        # TODO: A lot of rules are semantically very similar; we should probably
        # group their error codes somehow for clarity.
        pass

    def _register_rules(self):
        counter = PylintIDCounter(id_type="W", id_number=5200)
        msgs = dict()
        # Adds a stub rule, allowing you to run the checker without
        # actually enforcing anything; it's the first one, making its
        # ID deterministic.
        msgs[counter.get_next()] = ("Dille stub", "dille-stub", "Dille stub: ...")
        rules = self._state.rule_registry.all()
        for rule in rules:
            key = counter.get_next()
            rule_name = rule.name.replace("_", " ").title()
            msgs[key] = (
                # Entry name
                rule_name,
                # Entry ID (we use this to reference the entry)
                rule.id,
                # Entry message
                f"{rule.api_endpoint}: {rule.description if rule.description else rule_name}",
            )
        self.msgs = msgs
        self._rule_id_to_msgs_id_mapping = {rule[1]: msg_id for msg_id, rule in msgs.items()}

    @safe
    def close(self):
        super().close()
        if self._state.config.write_invocation_counts_on_close:
            self._state.invocation_counter.write(self._state.config.invocation_counts_output_file_path)
        if self._state.config.create_precomputed_files_on_close:
            logger.info("Writing precomputed properties to file(s)")
            writer = PrecomputeWriter(
                self._state.config.precompute_writer_type,
                self._state.config.global_precomputed_output_file_path,
                self._state.config.local_precomputed_properties_file_name_format,
            )
            writer.write()
        reset_property_calculator()

    def visit_module(self, node: nodes.Module) -> None:
        # A module whose walk failed halfway never reaches `leave_module`, so its deferred rules would otherwise be
        # evaluated with this module's.
        self._rule_evaluator.clear_deferred_rules()

    def leave_module(self, node: nodes.Module) -> None:
        # Pylint calls `leave_module` after walking the whole module, so every call in it is traced. `close` would be
        # too late: it runs once, after all modules.
        self._evaluate_deferred_rules()

    def visit_assign(self, node: nodes.Assign) -> None:
        for target in node.targets:
            self._add_data_trace(target)

    def visit_annassign(self, node: nodes.AnnAssign) -> None:
        self._add_data_trace(node.target)

    def visit_call(self, node: nodes.Call) -> None:
        self._evaluate_rules(node)
        self._add_call_trace(node)

    @safe
    def _add_data_trace(self, node: nodes.NodeNG):
        self._state.data_tracer.add_trace(node)

    @safe
    def _add_call_trace(self, node: nodes.Call | nodes.AnnAssign | nodes.Assign):
        self._state.call_tracer.add_trace(node)

    @safe
    def _evaluate_rules(self, node: nodes.Call):
        failures = self._rule_evaluator.evaluate_rules_for_call(node)
        for failure in failures:
            self._report_failed_rule(failure)

    @safe
    def _evaluate_deferred_rules(self) -> None:
        failures = self._rule_evaluator.evaluate_deferred_rules()
        for failure in failures:
            self._report_failed_rule(failure)

    def _report_failed_rule(self, failure: RuleResult) -> None:
        """Reports the failed rule at each of its related nodes, or at the call it was evaluated at if it names none."""
        # TODO: Several failures can relate the same node (e.g., every `predict` of a model relates its constructor),
        # which is then reported once for each failure.
        nodes_to_report = failure.related_nodes
        if len(nodes_to_report) == 0:
            # E.g., the result of a rule that returns a `bool`, or a `RuleResult` that names no related nodes.
            nodes_to_report = (failure.evaluated_node,)
        for node in nodes_to_report:
            self._report_failed_rule_at(node, failure.rule)

    def _report_failed_rule_at(self, node: nodes.NodeNG, failed_rule: Rule) -> None:
        # TODO: Loop unrolling and function unfolding duplicate code, so a rule may be evaluated on several copies of the
        # same source node, each reported at the same location (#104).
        original_span = find_original_span(node)
        if original_span is None:
            # The analyzed code cannot be traced back to an original source (e.g., in plugin mode or in tests).
            logger.debug("Reporting failed rule at its location in the analyzed code, as it has no traced origin.")
            self.add_message(failed_rule.id, node=node)
            return
        # Pylint requires a node for node-scoped messages; the explicitly passed location takes precedence.
        self.add_message(
            failed_rule.id,
            node=node,
            line=original_span.lineno,
            col_offset=original_span.col_offset,
            end_lineno=original_span.end_lineno,
            end_col_offset=original_span.end_col_offset,
        )
