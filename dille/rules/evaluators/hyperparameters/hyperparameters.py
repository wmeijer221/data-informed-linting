import logging
from collections.abc import Sequence
from typing import Any, Mapping, TypeAlias

import astroid.nodes as nodes

from dille.exceptions.dille_exception import DilleException
from dille.rules.evaluator import RuleEvaluationContext

logger = logging.getLogger(__name__)

SetToAnything: TypeAlias = None


def parameter_must_be_specified(context: RuleEvaluationContext, parameter: str | list[str]) -> bool:
    if isinstance(parameter, str):
        parameter = [parameter]
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    are_specified = all(not kwargs.is_default_kwarg(keyword=ele) for ele in parameter)
    return are_specified


def hyperparameter_must_be_greater_than(
    context: RuleEvaluationContext, parameter: str, threshold: int | float, inclusive: bool = False
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    setting = kwargs.get_const(keyword=parameter)
    if not isinstance(setting, int | float):
        return False
    if inclusive:
        high_enough = setting >= threshold
    else:
        high_enough = setting > threshold
    return high_enough


def hyperparameter_must_be_less_than(
    context: RuleEvaluationContext, parameter: str, threshold: int | float, inclusive: bool = False
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    setting = kwargs.get_const(keyword=parameter)
    if not isinstance(setting, int | float):
        raise DilleException(f"Evaluated parameter {setting} is not a number.")
    if inclusive:
        low_enough = setting <= threshold
    else:
        low_enough = setting < threshold
    return low_enough


def hyperparameter_must_be_between(
    context: RuleEvaluationContext, parameter: str, bounds: tuple[int | float, int | float], inclusive: bool = False
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    setting = kwargs.get_const(keyword=parameter)
    if not isinstance(setting, int | float):
        raise DilleException(f"Evaluated parameter {setting} is not a number.")
    if not (isinstance(bounds, Sequence) and len(bounds) == 2):
        raise DilleException("Bounds must be a list of two elements specifying the lower and upper bound.")
    lower, upper = bounds
    if inclusive:
        is_between = setting >= lower and setting <= upper
    else:
        is_between = setting > lower and setting < upper
    return is_between


def has_expected_parameters(
    call_node: nodes.Call, context: RuleEvaluationContext, expected_parameters: Mapping[str, list[Any] | SetToAnything]
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(call_node)
    for key, expected in expected_parameters.items():
        if isinstance(expected, list):
            try:
                got = kwargs.get_const(keyword=key)
            except NotImplementedError:
                return False
            is_expected = got in expected
            if not is_expected:
                return False
        elif expected is SetToAnything:
            is_unset = kwargs.is_default_kwarg(keyword=key)
            if is_unset:
                return False
        else:
            got = kwargs.get_const(keyword=key)
            is_the_same = got == expected
            if not is_the_same:
                return False
    return True


def is_constant(context: RuleEvaluationContext, target_parameter: str) -> bool:
    """
    Return whether the specified target parameter resolves to a constant.
    """
    try:
        kwargs = context.state.node_kwarg_resolver.get(context.call_node)
        const = kwargs.get_const(keyword=target_parameter)
    except Exception as ex:
        logger.error(("Tried and failed to resolve constant", context, ex))
        return False
    return const is not None


def no_constructor_hyperparameter_incompatibility(
    context: RuleEvaluationContext,
    expected_hyperparameters: Mapping[str, Any],
    required_constructor_parameters: Mapping[str, Any] | None = None,
) -> bool:
    """Check an estimator's constructor parameters, optionally under a prerequisite."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise DilleException("Could not resolve estimator constructor")
    constructor_kwargs = context.state.node_kwarg_resolver.get(constructor)

    if required_constructor_parameters:
        for parameter, expected in required_constructor_parameters.items():
            actual = constructor_kwargs.get_const(keyword=parameter)
            allowed = expected if isinstance(expected, list) else [expected]
            if actual not in allowed:
                return True

    for parameter, expected in expected_hyperparameters.items():
        actual = constructor_kwargs.get_const(keyword=parameter)
        if isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def hyperparameter_is_odd(context: RuleEvaluationContext, parameter: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    value = kwargs.get_const(keyword=parameter)
    if not isinstance(value, int):
        return False
    return value % 2 == 1


def property_less_than_constructor_hyperparameter(
    context: RuleEvaluationContext, data_parameter: str, property_name: str, parameter: str
) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    source = kwargs.get_node(keyword=data_parameter)
    if not isinstance(source, nodes.NodeNG):
        raise TypeError(f"{data_parameter} must be an astroid node")
    property_value = context.state.property_resolver.get_property(node=source, property=property_name, with_any_column=True)
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    if not isinstance(constructor, nodes.Call):
        raise DilleException("Could not resolve estimator constructor")
    constructor_kwargs = context.state.node_kwarg_resolver.get(constructor)
    hyperparameter_value = constructor_kwargs.get_const(keyword=parameter)
    if not isinstance(property_value, int | float) or not isinstance(hyperparameter_value, int | float):
        return False
    return hyperparameter_value <= property_value


def hyperparameter_pair_is_increasing(context: RuleEvaluationContext, parameter: str) -> bool:
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    try:
        value = kwargs.get_const(keyword=parameter)
    except NotImplementedError:
        value_node = kwargs.get(keyword=parameter)
        if not isinstance(value_node, nodes.Tuple | nodes.List):
            return False
        if not all(isinstance(element, nodes.Const) for element in value_node.elts):
            return False
        value = tuple(element.value for element in value_node.elts)
    if not isinstance(value, Sequence) or len(value) != 2:
        return False
    return value[0] < value[1]
