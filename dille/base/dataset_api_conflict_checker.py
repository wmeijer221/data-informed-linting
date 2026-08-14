import logging
import tempfile
from typing import Optional

import astroid.nodes as nodes
from pylint.checkers import BaseChecker
from pylint.interfaces import UNDEFINED

from dille.ast_transformation.node_identity import get_identity, has_identity
from dille.astroid.name import SUBSCRIPT_NAME_FORMAT, resolve_named_object

# from dille.ast_transformation.old.transform import MLCodeTransformer
from dille.astroid.types import AstroidName
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.loaders.precomputed.writer import PrecomputeWriter
from dille.exceptions.safe import safe
from dille.guarantees.calculator import GuaranteeCalculator
from dille.guarantees.loading import GuaranteeLoader
from dille.properties.property_helper import PropertyHelper
from dille.rules.evaluator import RuleEvaluator
from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTrace, DataTracer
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

        self._property_helper = PropertyHelper(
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
            self._property_helper,
            self._rules,
            self._check_is_allowed_rule,
        )

        self._set_rules_as_msgs()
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

    def _check_is_allowed_rule(self, rule: Rule) -> bool:
        """
        Verification step used to verify whether the rule that
        could be enforced, should be enforced, or whether it's
        disabled in the inter.
        """
        # NOTE: This is done here because PyLint linters don't
        # provide a reasonable interface that would suit doing
        # this check anywhere else without passing the linter
        # along.
        msgs_key = rule_to_msg_key(rule)
        msgs_id = self._rule_id_to_msgs_id_mapping[msgs_key]
        is_enabled = self.linter.is_message_enabled(msgs_id)
        return is_enabled

    def _set_rules_as_msgs(self):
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

    def close(self):
        super().close()
        if not self._config.create_precomputed_files_on_close:
            return
        logger.info("Writing precomputed properties to file(s)")
        try:
            writer = PrecomputeWriter(
                self._config.precompute_writer_type,
                self._data_tracer,
                self._config.global_precomputed_output_file_path,
                self._config.local_precomputed_properties_file_name_format,
            )
            writer.write()
        except Exception as ex:
            logger.error(("Failed writing precomputed files", ex))

    def visit_module(self, module: nodes.Module):
        # We can write the transformed AST to file as a debug option.
        if self._config.write_transformed_ast_to_tmp_file:
            with tempfile.NamedTemporaryFile(mode="w", delete=True, suffix=".py") as f:
                transformed_code = module.root().as_string()
                f.write(transformed_code)
                logger.info(f'Writing transformed code to temp file: "{f.name}"')

    def visit_assign(self, assign_node: nodes.Assign) -> None:
        for target in assign_node.targets:
            _ = self._add_data_trace_for_node(target)
        self._add_call_trace_for_node(assign_node)

    def visit_annassign(self, annassign_node: nodes.AnnAssign) -> None:
        self._add_data_trace_for_node(annassign_node.target)
        self._add_call_trace_for_node(annassign_node)

    def visit_call(self, call_node: nodes.Call) -> None:
        self._evaluate_rules_on(call_node)
        self._add_call_trace_for_node(call_node)

    # TODO: Some of these calls yield HUGE error logs, which are very hard to read.
    # We should extract the most important details somehow, and just print the rest
    # to an error log file. (This applies to all methods marked as `safe`.)
    @safe
    def visit_subscript(self, subscript_node: nodes.Subscript) -> None:
        # If there's not trace for the parent object, there's no need to add one
        # for the subscript.
        if not isinstance(subscript_node.value, AstroidName | nodes.Subscript):
            return
        parent_trace = self._data_tracer.get_trace(subscript_node.value)
        if parent_trace is None:
            return
        if isinstance(subscript_node.slice, nodes.Const):
            cols = [subscript_node.slice]
        elif isinstance(subscript_node.slice, nodes.List):
            cols = subscript_node.slice.elts
        else:
            # NOTE: This is not a great way to deal with this, however, the plugin should not crash any time this
            # happens either. Not supporting these cases might cause silent bugs as we simply skip information
            # (though, e.g., slices contiain) limited information to begin with.
            logger.error(("Subscript slice type not supported", subscript_node.slice))
            return
        base_key = resolve_named_object(subscript_node.value)
        base_node = self._data_tracer.get_trace(subscript_node.value)
        if not isinstance(base_node, DataTrace):
            # TODO: This sometimes happens in assert statements, returning None.
            raise ValueError("returned base_node is not a DataTrace object")
        base_node = base_node._node
        for col in cols:
            if not isinstance(col, nodes.Const):
                continue
            col_name = SUBSCRIPT_NAME_FORMAT.format(col.value)
            key = (*base_key, col_name)
            self._add_data_trace_for_node(base_node, key)

    @safe
    def _add_call_trace_for_node(self, node: nodes.NodeNG):
        self._call_tracer.add_trace(node)

    @safe
    def _add_data_trace_for_node(self, node: nodes.NodeNG, key: Optional[nodes.NodeNG] = None):
        if key is not None:
            self._data_tracer.add_trace_from_key(key, node)
        else:
            self._data_tracer.add_trace(node)

    @safe
    def _evaluate_rules_on(self, call_node: nodes.Call):
        failed_rules = self._rule_evaluator.evaluate_rules_for_call(call_node)
        for rule in failed_rules:
            self._report_failed_contract(call_node, rule)

    def _report_failed_contract(self, call_node: nodes.Call, failed_rule: Rule) -> None:
        encoded_name = rule_to_msg_key(failed_rule)
        # TODO: specify confidence level somehow. This is likely
        # rule-dependent, so likely should be propagated to the
        # specific functions.
        confidence = UNDEFINED
        if has_identity(call_node):
            # Grabs the pre-AST-transformed node details.
            origin = get_identity(call_node)
            self.add_message(
                encoded_name,
                confidence=confidence,
                line=origin.lineno,
                end_lineno=origin.end_lineno,
                col_offset=origin.col_offset,
                end_col_offset=origin.end_col_offset,
            )
        else:
            logger.error("Reporting failed contract without traced identity")
            violating_node = call_node
            self.add_message(encoded_name, confidence=confidence, node=violating_node)


def rule_to_msg_key(rule: Rule) -> str:
    """Helper method that transforms a rule into our pylint ID format."""
    encoded_name = RULE_ID_FORMAT.format(id=rule.id, name=rule.rule_name)
    encoded_name = encoded_name.lower().replace(" ", "-")
    return encoded_name
