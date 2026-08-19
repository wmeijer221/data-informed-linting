import logging

import astroid.nodes as nodes
from pylint.checkers import BaseChecker

from dille.ast_transformation.node_identity import get_identity, has_identity

# from dille.ast_transformation.old.transform import MLCodeTransformer
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.precomputed.writer import PrecomputeWriter
from dille.exceptions.safe import safe
from dille.guarantees.calculator import GuaranteeCalculator
from dille.guarantees.calculators.shadow import reset_property_calculator
from dille.guarantees.loading import GuaranteeLoader
from dille.rules.evaluator import RuleEvaluator
from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver
from dille.util.json_directory_reader import JsonDirectoryReader, filter_underscored_files
from dille.util.pylint_id_counter import PylintIDCounter

# TODO: We could actively consider sklearn's pipelines somehow:
# https://scikit-learn.org/1.5/modules/generated/sklearn.pipeline.Pipeline.html#pipeline
# it does not seem to be very actively used, however.

logger = logging.getLogger(__name__)

RULE_ID_FORMAT = "dille-{id}-{name}"


# TODO: dil-experimentation implements a series of `ast.NodeTransformer`s, we should consider integrating this
# with dille, such that it preprocesses the tree in the visit_module method, maps new nodes onto old nodes,
# analyzes the new AST, and reports any issues on that with respect to the old node.


class DatasetApiConflictChecker(BaseChecker):
    """
    General checker interface that is responsible for propagating checker interface methods
    (i.e., visiting a specific AST node) to control logic. This includes tracing method
    calls, dataset properties, evaluating rules, and evaluating API guarantees.
    """

    # TODO: We probably want to separate BaseChecker interface methods and control logic into different classes (MVC-like).
    # Preferably, this should ONLY be a checker; currently, it also does node transformation, and persistent state management

    name = "data-api-conflict"
    priority = -1
    msgs = dict()
    options = tuple()

    def __init__(self, linter, config: DatasetApiConflictCheckerConfig | None = None):
        self._config = config if config else DatasetApiConflictCheckerConfig()
        self._data_tracer = DataTracer()
        self._call_tracer = CallTracer(self._data_tracer)

        # TODO: Add something like this back when the Code Transformer is fixed.
        # self._tree_transformer = MLCodeTransformer()

        guarantee_reader = JsonDirectoryReader(
            self._config.guarantee_definition_path, path_filter=filter_underscored_files, is_nested=True
        )
        guarantees = GuaranteeLoader(
            guarantee_reader, load_depricated=self._config.load_depricated_guarantees
        ).load_per_api_endpoint()
        self._guarantee_evaluator = GuaranteeCalculator(self._call_tracer, self._data_tracer, guarantees)

        self._property_resolver = PropertyResolver(
            data_tracer=self._data_tracer,
            call_tracer=self._call_tracer,
            guarantee_calculator=self._guarantee_evaluator,
            config=self._config,
        )

        # TODO: Build the directory reader somewhere else and make it configurable.
        rule_reader = JsonDirectoryReader(
            self._config.rule_definition_path, path_filter=filter_underscored_files, is_nested=True
        )
        self._rules = RuleLoader(rule_reader, load_depricated=self._config.load_depricated_rules).load_per_api_endpoint()
        self._rule_evaluator = RuleEvaluator(
            self._data_tracer,
            self._call_tracer,
            self._property_resolver,
            self._rules,
            self._check_rule_is_enabled,
        )

        self._register_rules()
        # # NOTE: `super` MUST be called after our initialization as it caches `msgs` etc.
        # # This means we have to set those properly upfront and cannot update them afterwards.
        super().__init__(linter)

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

    def _check_rule_is_enabled(self, rule: Rule) -> bool:
        """
        Verification step used to verify whether the rule that
        could be enforced, should be enforced, or whether it's
        disabled in the linter.
        """
        # NOTE: This is done here because PyLint linters don't
        # provide a reasonable interface that would suit doing
        # this check anywhere else without passing the linter
        # along.
        msgs_key = rule_to_msg_key(rule)
        msgs_id = self._rule_id_to_msgs_id_mapping[msgs_key]
        is_enabled = self.linter.is_message_enabled(msgs_id)
        return is_enabled

    def _register_rules(self):
        counter = PylintIDCounter(id_type="W", id_number=5200)
        msgs = dict()
        # Adds a stub rule, allowing you to run the checker without
        # actually enforcing anything; it's the first one, making its
        # ID deterministic.
        msgs[counter.get_next()] = ("Dille stub", "dille-stub", "Dille stub: ...")
        for _, method_rules in self._rules.items():
            for rule in method_rules:
                key = counter.get_next()
                msgs[key] = (
                    # Entry name
                    rule.rule_name,
                    # Entry ID (we use this to reference the entry)
                    rule_to_msg_key(rule),
                    # Entry message
                    f"{rule.api}.{rule.endpoint}: {rule.description}",
                )
        self.msgs = msgs
        self._rule_id_to_msgs_id_mapping = {rule[1]: msg_id for msg_id, rule in msgs.items()}

    @safe
    def close(self):
        super().close()
        if self._config.create_precomputed_files_on_close:
            logger.info("Writing precomputed properties to file(s)")
            writer = PrecomputeWriter(
                self._config.precompute_writer_type,
                self._config.global_precomputed_output_file_path,
                self._config.local_precomputed_properties_file_name_format,
            )
            writer.write()
        reset_property_calculator()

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
        self._data_tracer.add_trace(node)

    @safe
    def _add_call_trace(self, node: nodes.Call | nodes.AnnAssign | nodes.Assign):
        self._call_tracer.add_trace(node)

    def _evaluate_rules(self, node: nodes.Call):
        failed_rules = self._rule_evaluator.evaluate_rules_for_call(node)
        for rule in failed_rules:
            self._report_failed_rule(node, rule)

    def _report_failed_rule(self, node: nodes.Call, failed_rule: Rule) -> None:
        encoded_name = rule_to_msg_key(failed_rule)
        if has_identity(node):
            # Grabs the pre-AST-transformed node details.
            origin = get_identity(node)
            self.add_message(
                encoded_name,
                line=origin.lineno,
                end_lineno=origin.end_lineno,
                col_offset=origin.col_offset,
                end_col_offset=origin.end_col_offset,
            )
        else:
            logger.error("Reporting failed contract without traced identity")
            self.add_message(encoded_name, node=node)


def rule_to_msg_key(rule: Rule) -> str:
    """Helper method that transforms a rule into our pylint ID format."""
    encoded_name = RULE_ID_FORMAT.format(id=rule.id, name=rule.rule_name)
    encoded_name = encoded_name.lower().replace(" ", "-")
    return encoded_name
