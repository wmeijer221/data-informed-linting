"""Reusable detection of multiple model comparisons on one test-data source."""

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, overload
from weakref import WeakKeyDictionary

import astroid.nodes as nodes

from dille.astroid_tools.types import AstroidName
from dille.exceptions.safe import safe
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.evaluators.sklearn_endpoint_sets import ALL_EVALUATION_METRIC_FUNCTIONS, ALL_SCORING_FUNCTIONS
from dille.rules.evaluators.structural.dataset_signatures import DatasetSignatureCache, dataset_signature, get_data_receiver

_COMPARISON_CACHE: WeakKeyDictionary[nodes.Module, dict[nodes.Call, bool]] = WeakKeyDictionary()


@dataclass(frozen=True)
class EvaluationComparisonConfig:
    metric_api_prefix: str
    metric_names: Collection[str]
    # Maps metric functions to the parameter that receives the predictions. Calls to other functions in
    # `metric_names` fall back to their second positional argument.
    prediction_arguments: Mapping[str, str]
    prediction_methods: Collection[str]
    prediction_data_parameter: str
    training_data_parameter: str
    fit_method_suffix: str
    preprocessing_methods: Collection[str]


__comparison_metric_names = set(ALL_EVALUATION_METRIC_FUNCTIONS)
__comparison_metric_names.update(ALL_SCORING_FUNCTIONS)

SKLEARN_EVALUATION_COMPARISON_CONFIG = EvaluationComparisonConfig(
    metric_api_prefix="sklearn.metrics.",
    metric_names=frozenset(__comparison_metric_names),
    prediction_arguments=ALL_EVALUATION_METRIC_FUNCTIONS,
    prediction_methods=("predict", "predict_proba", "predict_log_proba", "decision_function"),
    prediction_data_parameter="X",
    training_data_parameter="X",
    fit_method_suffix=".fit",
    preprocessing_methods=("transform", "fit_transform"),
)


class MultipleComparisonsEvaluator:
    def __init__(self, config: EvaluationComparisonConfig) -> None:
        self._config = config
        # Shared by all comparison records of an evaluation, so that common ancestors yield the very same
        # sub-signature objects; tuple comparison skips identical elements, which keeps comparing records linear.
        self._signature_cache: DatasetSignatureCache = dict()
        self._source_signature_cache: DatasetSignatureCache = dict()

    def evaluate(self, context: RuleEvaluationContext) -> bool:
        module = context.call_node.root()
        if not isinstance(module, nodes.Module):
            raise TypeError(f"Expected an Astroid module root, received {type(module)}.")
        cached_results = _COMPARISON_CACHE.setdefault(module, dict())
        if context.call_node in cached_results:
            result = cached_results[context.call_node]
            return result
        current_record = self._comparison_record(context.call_node, context)
        if current_record is None:
            if self._is_untraceable_prediction(context):
                result = True  # Unrelated or untraceable predictions are outside this rule.
                cached_results[context.call_node] = result
                return result
            raise ValueError(f"Could not establish a comparison record for {context.call_node.as_string()}.")
        if current_record[1] is None:
            result = True  # Evaluations on training data are not test-data comparisons.
            cached_results[context.call_node] = result
            return result
        result = True
        for call in module.nodes_of_class(nodes.Call):
            if call is context.call_node:
                continue
            other_record = self._safe_comparison_record(call, context)
            if other_record is None:
                continue
            other_model, other_test_source = other_record
            current_model, current_test_source = current_record
            if other_test_source is not None and other_model != current_model and other_test_source == current_test_source:
                result = False
                break
        cached_results[context.call_node] = result
        return result

    def _is_untraceable_prediction(self, context: RuleEvaluationContext) -> bool:
        endpoint = context.state.call_name_resolver.resolve(context.call_node)
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)
        argument_name = self._prediction_argument_name(endpoint)
        prediction = _prediction_argument(kwargs, context.call_node, argument_name)
        if prediction is None:
            result = False  # A missing prediction is malformed for a metric comparison.
            return result
        resolved_prediction = _resolve_assigned_value(prediction, context)
        is_untraceable = not isinstance(resolved_prediction, nodes.Call)
        return is_untraceable

    @safe
    def _safe_comparison_record(
        self, call: nodes.Call, context: RuleEvaluationContext
    ) -> tuple[nodes.AssignName, tuple[object, ...] | None] | None:
        """
        Comparison record of another call in the module, or `None` when its analysis crashes. A crashing call is
        thereby ignored instead of disrupting the evaluation of the current call, at the cost of missing any
        comparison with it.
        """
        return self._comparison_record(call, context)

    def _comparison_record(
        self, call: nodes.Call, context: RuleEvaluationContext
    ) -> tuple[nodes.AssignName, tuple[object, ...] | None] | None:
        endpoint = context.state.call_name_resolver.resolve(call)
        if endpoint is None or not endpoint.startswith(self._config.metric_api_prefix):
            return None
        if endpoint.rsplit(".", 1)[-1] not in self._config.metric_names:
            return None
        kwargs = context.state.node_kwarg_resolver.get(call)
        prediction = _prediction_argument(kwargs, call, self._prediction_argument_name(endpoint))
        if prediction is None:
            raise ValueError(f"Could not find a prediction argument for {endpoint}.")
        prediction_call = _resolve_assigned_value(prediction, context)
        if not isinstance(prediction_call, nodes.Call):
            return None
        if not isinstance(prediction_call.func, nodes.Attribute):
            raise TypeError(f"Expected prediction call attribute, received {type(prediction_call.func)}.")
        # TODO: Predictions passed through NumPy functions (e.g., `numpy.argmax(model.predict_proba(X), axis=1)`) and
        # baselines built with NumPy (e.g., `numpy.zeros_like(y_test)`) are unsupported and raise here (#93).
        if prediction_call.func.attrname not in self._config.prediction_methods:
            raise ValueError(f"Unsupported prediction method {prediction_call.func.attrname}.")
        receiver = prediction_call.func.expr
        if not isinstance(receiver, AstroidName):
            return None
        model = context.state.data_tracer.resolve_to_canonical_name_node(receiver)
        prediction_kwargs = context.state.node_kwarg_resolver.get(prediction_call, set_defaults=False)
        test_data = prediction_kwargs.get_node(keyword=self._config.prediction_data_parameter)
        fit_call = context.state.call_tracer.get_last_call_of_type(prediction_call, f"*{self._config.fit_method_suffix}")
        if not isinstance(fit_call, nodes.Call):
            raise TypeError("Expected a fit call.")
        fit_kwargs = context.state.node_kwarg_resolver.get(fit_call, set_defaults=False)
        training_data = fit_kwargs.get_node(keyword=self._config.training_data_parameter)
        test_signature = dataset_signature(test_data, context, self._signature_cache)
        training_signature = dataset_signature(training_data, context, self._signature_cache)
        if test_signature == training_signature:
            record = (model, None)
            return record
        test_source_signature = _dataset_source_signature(
            test_data, context, self._config.preprocessing_methods, self._source_signature_cache
        )
        record = (model, test_source_signature)
        return record

    def _prediction_argument_name(self, endpoint: str | None) -> str | None:
        if endpoint is None:
            return None  # An unresolved call has no known prediction parameter.
        endpoint_parts = endpoint.rsplit(".", 1)
        endpoint = endpoint_parts[-1]
        argument_name = self._config.prediction_arguments.get(endpoint)
        return argument_name


@overload
def no_multiple_comparisons_with_test_data(context: RuleEvaluationContext, *, config: EvaluationComparisonConfig) -> bool: ...


@overload
def no_multiple_comparisons_with_test_data(context: RuleEvaluationContext, *, config: dict[str, Any]) -> bool: ...


def no_multiple_comparisons_with_test_data(
    context: RuleEvaluationContext, *, config: EvaluationComparisonConfig | dict[str, Any]
) -> bool:
    if isinstance(config, dict):
        config = EvaluationComparisonConfig(**config)
    evaluator = MultipleComparisonsEvaluator(config)
    result = evaluator.evaluate(context)
    return result


def _prediction_argument(kwargs: Any, call: nodes.Call, argument_name: str | None) -> nodes.NodeNG | None:
    if argument_name is not None and kwargs.has(keyword=argument_name):
        prediction = kwargs.get(keyword=argument_name)
        if isinstance(prediction, nodes.NodeNG):
            return prediction
    if len(call.args) > 1:
        prediction = call.args[1]
        return prediction
    return None


def _resolve_assigned_value(value: nodes.NodeNG, context: RuleEvaluationContext) -> nodes.NodeNG | None:
    if not isinstance(value, AstroidName):
        return value
    key = context.state.data_tracer.get_singular_key(value)
    if not context.state.data_tracer.trace_exists(key):
        return None
    value_node = context.state.data_tracer.resolve_to_assigned_value_node(value)
    return value_node


def _dataset_source_signature(
    node: nodes.NodeNG,
    context: RuleEvaluationContext,
    preprocessing_methods: Collection[str],
    cache: DatasetSignatureCache,
) -> tuple[object, ...]:
    """
    Memoized entry point of `_compute_dataset_source_signature`. Datasets commonly reach the
    same ancestor through multiple arguments (e.g., `pd.merge(df, df)`), so walking them without
    a cache is exponential in the number of such steps. The cache must not be shared between
    different `preprocessing_methods`, as those affect the signature.
    """
    if node in cache:
        cached_signature = cache[node]
        return cached_signature
    signature = _compute_dataset_source_signature(node, context, preprocessing_methods, cache)
    cache[node] = signature
    return signature


def _compute_dataset_source_signature(
    node: nodes.NodeNG,
    context: RuleEvaluationContext,
    preprocessing_methods: Collection[str],
    cache: DatasetSignatureCache,
) -> tuple[object, ...]:
    if isinstance(node, AstroidName):
        resolved = _resolve_assigned_value(node, context)
        if resolved is not None and resolved is not node:
            signature = _dataset_source_signature(resolved, context, preprocessing_methods, cache)
            return signature
    if isinstance(node, nodes.Call):
        if isinstance(node.func, nodes.Attribute) and node.func.attrname in preprocessing_methods:
            if len(node.args) != 1:
                raise ValueError(f"Expected one input argument for preprocessing call {node.as_string()}.")
            signature = _dataset_source_signature(node.args[0], context, preprocessing_methods, cache)
            return signature
        positional_arguments = list()
        receiver = get_data_receiver(node, context)
        if receiver is not None:
            # Distinct test sets that go through the same method (e.g., `test.drop(columns=...)`) only differ in the data
            # that the method is called on.
            receiver_signature = _dataset_source_signature(receiver, context, preprocessing_methods, cache)
            positional_arguments.append(receiver_signature)
        positional_arguments.extend(
            _dataset_source_signature(argument, context, preprocessing_methods, cache) for argument in node.args
        )
        arguments = tuple(positional_arguments)
        keyword_arguments = tuple(
            (keyword.arg, _dataset_source_signature(keyword.value, context, preprocessing_methods, cache))
            for keyword in node.keywords
        )
        signature = ("call", _call_name(node, context), arguments, keyword_arguments)
        return signature
    if isinstance(node, nodes.Subscript):
        signature = _dataset_source_signature(node.value, context, preprocessing_methods, cache)
        return signature
    signature = (type(node).__name__, node.as_string())
    return signature


def _call_name(call: nodes.Call, context: RuleEvaluationContext) -> str:
    endpoint = context.state.call_name_resolver.resolve(call)
    if endpoint is not None:
        return endpoint
    result = call.func.as_string()
    return result
