from collections.abc import Sequence, Mapping
from dataclasses import dataclass
from enum import Enum
import logging

import astroid

from dille.astroid.type_inference import AstroidImportNameResolver
from dille.rules.rule import Rule
from dille.properties.property_helper import PropertyHelper
from dille.definitions.prerequisites.evaluate import PrerequisiteEvaluator
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.enriched_kwargs import extract_call_arguments_from_call, EnrichedKwargs
from dille.util.dynamic_imports import import_object
from dille.util.exceptions.dille_exception import DilleException

logger = logging.getLogger(__name__)


class RuleEvalState(Enum):
    Passed = 0
    Failed = 1
    Error = -1


@dataclass
class RuleEvaluationContext:
    property_helper: PropertyHelper
    call_node: astroid.Call
    call_tracer: CallTracer
    data_tracer: DataTracer
    rule: Rule
    kwargs: EnrichedKwargs

    def __post_init__(self):
        assert self.property_helper is not None
        assert self.call_node is not None
        assert self.call_tracer is not None
        assert self.data_tracer is not None
        assert self.rule is not None
        assert self.kwargs is not None


class RuleEvaluator:
    def __init__(
        self,
        data_tracer: DataTracer,
        call_tracer: CallTracer,
        property_helper: PropertyHelper,
        rules: Mapping[str, Sequence[Rule]],
        fail_rules_on_dille_exception: bool,
    ):
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer
        self._property_helper = property_helper
        self._rules = rules
        self._prerequisite_evaluator = PrerequisiteEvaluator(self._data_tracer, self._call_tracer)
        self._fail_rules_on_dille_exception = fail_rules_on_dille_exception
        self._name_resolver = AstroidImportNameResolver(self._data_tracer, use_cache=True)

    def evaluate_rules_for_call(self, call_node: astroid.Call) -> Sequence[Rule]:
        try:
            func_id = self._name_resolver.get_import_name_of_call(call_node)
        except Exception as ex:
            # TODO: This happens when e.g., the varable that's being called was
            # assigned from a subscript earlier. e.g., `x = df['x']; x.head()`.
            # it will try to resolve the method name from the subscript, which
            # obviously doesn't work.
            # NOTE: Yes, this should be a tuple.
            logger.error(("Failed resolving function ID for call node", call_node, ex))
            return []

        # func_id2 = call_node.inferred()

        if func_id not in self._rules:
            logger.warning(f"Could not find rules for function id '{func_id}'")
            return []

        logger.info(f"Evaluating contract for '{func_id}'")
        rules = self._rules[func_id]
        prereqs = [
            self._prerequisite_evaluator.meets_parameter_set_requirement,
            self._prerequisite_evaluator.meets_parameter_set_to_requirement,
            self._prerequisite_evaluator.meets_constructor_set_requirement,
            self._prerequisite_evaluator.meets_constructor_set_to_requirement,
        ]
        rules = [rule for rule in rules if all(prereq(rule, call_node) for prereq in prereqs)]
        failed_rules = [rule for rule in rules if self.evaluate(call_node, rule) == RuleEvalState.Failed]
        return failed_rules

    def evaluate(self, node: astroid.Call, rule: Rule) -> RuleEvalState:
        eval_method = import_object(rule.evaluator_function)
        kwargs = extract_call_arguments_from_call(node, self._data_tracer)
        context = RuleEvaluationContext(self._property_helper, node, self._call_tracer, self._data_tracer, rule, kwargs)
        try:
            passed = eval_method(context)
            state = RuleEvalState.Passed if passed else RuleEvalState.Failed
        except Exception as ex:
            # NOTE: Yes, this should be a tuple.
            logger.error((f"Failed evaluating rule (with {self._fail_rules_on_dille_exception=})", rule, node, ex))
            if self._fail_rules_on_dille_exception and isinstance(ex, DilleException):
                state = RuleEvalState.Failed
            else:
                state = RuleEvalState.Error
        return state
