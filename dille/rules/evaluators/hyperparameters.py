from collections.abc import Mapping, Sequence
from enum import Enum
from numbers import Number

import astroid.nodes as nodes

from dille.astroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.exceptions.dille_exception import DilleException
from dille.rules.decorators import dataframe_rule
from dille.rules.evaluator import RuleEvaluationContext


def parameter_must_be_specified(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("parameter")
    if isinstance(target, str):
        target = [target]
    kwargs = context.kwargs
    are_specified = all(not kwargs.is_default_kwarg(ele) for ele in target)
    return are_specified


def no_constructor_hyperparameter_incompatibility(context: RuleEvaluationContext) -> bool:
    full_endpoint = context.rule.get_full_endpoint()
    con_call = context.call_tracer.get_constructor_of(context.call_node, full_endpoint)
    is_compatible = _has_expected_parameters(con_call, context)
    return is_compatible


def no_hyperparameter_incompatibility(context: RuleEvaluationContext) -> bool:
    is_compatible = _has_expected_parameters(context.call_node, context)
    return is_compatible


def hyperparameter_must_be_greater_than(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("parameter")
    setting = context.kwargs.get_const(target)
    if not isinstance(setting, Number):
        return False
    threshold = context.rule.get_variable("threshold")
    if context.rule.safe_get_variable("inclusive", False):
        high_enough = setting >= threshold
    else:
        high_enough = setting > threshold
    return high_enough


def hyperparameter_must_be_less_than(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("parameter")
    setting = context.kwargs.get_const(target)
    if not isinstance(setting, Number):
        raise DilleException(f"Evaluated parameter {setting} is not a number.")
    threshold = context.rule.get_variable("threshold")

    if context.rule.safe_get_variable("inclusive", False):
        low_enough = setting <= threshold
    else:
        low_enough = setting < threshold
    return low_enough


def hyperparameter_must_be_between(context: RuleEvaluationContext) -> bool:
    target = context.rule.get_variable("parameter")
    setting = context.kwargs.get_const(target)
    if not isinstance(setting, Number):
        raise DilleException(f"Evaluated parameter {setting} is not a number.")
    threshold = context.rule.get_variable("bounds")
    if not (isinstance(threshold, Sequence) and len(threshold) == 2):
        raise DilleException("Bounds must be a list of two elements specifying the lower and upper bound.")
    lower, upper = threshold
    if context.rule.safe_get_variable("inclusive", False):
        is_between = setting >= lower and setting <= upper
    else:
        is_between = setting > lower and setting < upper
    return is_between


def _has_expected_parameters(call_node: nodes.Call, context: RuleEvaluationContext) -> bool:
    expected_hyperparameters = context.rule.get_variable("expected_hyperparameters")
    kwargs = build_enriched_kwargs_from_call(call_node, context.data_tracer)
    if not isinstance(expected_hyperparameters, Mapping):
        raise DilleException("expected_hyperparameters in `variables` is not a mapping.")
    for key, expected in expected_hyperparameters.items():
        got = kwargs.get_const(key)
        if isinstance(got, Enum):
            # TODO: We don't support Enums hyperparameters right now.
            continue
        if isinstance(expected, str):
            if got != expected:
                return False
        else:
            if got not in expected:
                return False
    return True


@dataframe_rule()
def property_less_than_constructor_hyperparameter(context: RuleEvaluationContext, target: nodes.NodeNG, column: str) -> bool:
    constr_call = context.call_tracer.get_constructor_of(context.call_node)
    constr_kwargs = build_enriched_kwargs_from_call(constr_call, context.data_tracer)
    target_parameter = context.rule.get_variable("parameter")
    parameter = constr_kwargs.get_const(target_parameter)
    target = context.rule.get_variable("target")
    target = context.kwargs.get(target)
    prop = context.rule.get_variable("property")
    val = context.property_resolver.get_properties(node=target, properties=prop, column_name=column)
    if context.rule.safe_get_variable("inclusive", False):
        low_enough = val <= parameter
    else:
        low_enough = val < parameter
    return low_enough


@dataframe_rule()
def property_greater_than_constructor_hyperparameter(context: RuleEvaluationContext, target: nodes.NodeNG, column: str) -> bool:
    # TODO: Replace these methods with operators, like we're doing in `_evaluate_comparison` for the prerequisites.
    constr_call = context.call_tracer.get_constructor_of(context.call_node)
    constr_kwargs = build_enriched_kwargs_from_call(constr_call, context.data_tracer)
    target_parameter = context.rule.get_variable("parameter")
    parameter = constr_kwargs.get_const(target_parameter)
    target = context.rule.get_variable("target")
    target = context.kwargs.get(target)
    prop = context.rule.get_variable("property")
    val = context.property_resolver.get_properties(node=target, properties=prop, column_name=column)
    if context.rule.safe_get_variable("inclusive", False):
        high_enough = val >= parameter
    else:
        high_enough = val > parameter
    return high_enough


def hyperparameter_is_odd(context: RuleEvaluationContext) -> bool:
    target_parameter = context.rule.get_variable("parameter")
    parameter = context.kwargs.get_const(target_parameter)
    is_odd = parameter % 2 == 1
    return is_odd
