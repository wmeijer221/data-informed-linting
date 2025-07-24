from collections.abc import Mapping, Sequence
import operator
from typing import Any

import astroid

from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    CallParameterPrerequisite,
)
from dille.tracing.call_tracer import CallTracer
from dille.util.astroid.call_interface import extract_call_arguments_from_node, Kwargs
from dille.util.astroid.stringify import stringify
from dille.util.exceptions.dille_exception import DilleException

# TODO: The naming `set` and `set to` etc. is inconsistent across this script and the definitions.
# TODO: We probably want  to replace this with something like conjunctive normal form as that's much
# more flexible; currently, we need to define more rules to allow for OR-clauses.


class PrerequisiteEvaluationException(DilleException):
    pass


SUPPORTED_COMPARISONS = {
    "==": operator.eq,
    "!=": operator.ne,
    ">": operator.gt,
    "<": operator.lt,
    ">=": operator.ge,
    "<=": operator.le,
}


def meets_constructor_set_to_requirement(
    prereq: ConstructorParameterPrerequisite | Any,
    call_node: astroid.Call,
    call_tracer: CallTracer,
) -> bool:
    """
    Evaluates whether the constructor prerequisite is met.
    For example, if some specific hyperparrameter needs to be set
    for the rule to be relevant.

    If there is no requirement, it is automatically met, but if
    there is a requirement that cannot be verified, it automatically
    fails to meet it.
    """
    if not isinstance(prereq, ConstructorParameterPrerequisite):
        return True

    if prereq.with_constructor_parameter is None and prereq.without_constructor_parameter is None:
        return True

    constructor = call_tracer.get_constructor_of(call_node)
    if constructor is None:
        raise PrerequisiteEvaluationException(
            f"No associated constructor for", call_node)

    meets_req = _meets_parameter_set_to_requirement(
        constructor, prereq.with_constructor_parameter, prereq.without_constructor_parameter
    )
    return meets_req


def meets_parameter_set_to_requirement(
    prereq: CallParameterPrerequisite | Any,
    call_node: astroid.Call,
) -> bool:
    if not isinstance(prereq, CallParameterPrerequisite):
        return True

    meets_req = _meets_parameter_set_to_requirement(
        call_node, prereq.with_call_parameter, prereq.without_call_parameter
    )
    return meets_req


def _meets_parameter_set_to_requirement(
    call_node: astroid.Call, with_parameter: Mapping[str, Any] | None, without_parameter: Mapping[str, Any] | None
) -> bool:
    kwargs = extract_call_arguments_from_node(call_node)
    if with_parameter is not None:
        for keyword, prerequisite in with_parameter.items():
            if not _meets_set_to_prerequisite(kwargs, keyword, prerequisite):
                return False

    if without_parameter is not None:
        for keyword, prerequisite in without_parameter.items():
            if _meets_set_to_prerequisite(kwargs, keyword, prerequisite):
                return False
    return True


def _evaluate_comparison(value: Any, prerequisite: Mapping[str, str | Any]) -> bool:
    op = prerequisite["op"]
    op = SUPPORTED_COMPARISONS[op]
    thresh = prerequisite["threshold"]
    fits = op(value, thresh)
    return fits


def _meets_set_to_prerequisite(kwargs: Kwargs, keyword: str, prerequisite: Any):
    value = kwargs.get_const(keyword)
    is_sequence = isinstance(
        prerequisite, Sequence) and not isinstance(prerequisite, str)
    is_dict = isinstance(prerequisite, Mapping)

    passed = (
        (is_sequence and value in prerequisite)
        or (is_dict and _evaluate_comparison(value, prerequisite))
        or (value == prerequisite)
    )
    return passed


def meets_constructor_set_requirement(
    prereq: ConstructorParameterPrerequisite | Any,
    call_node: astroid.Call,
    call_tracer: CallTracer,
) -> bool:
    if not isinstance(prereq, ConstructorParameterPrerequisite):
        return True
    if prereq.with_set_constructor_parameter is None and prereq.without_set_constructor_parameter is None:
        return True
    constructor = call_tracer.get_constructor_of(call_node)
    if constructor is None:
        raise PrerequisiteEvaluationException(
            f"No associated constructor for", call_node)
    meets_req = _meets_parameter_set_requirement(
        constructor, prereq.with_set_constructor_parameter, prereq.without_set_constructor_parameter
    )
    return meets_req


def meets_parameter_set_requirement(prereq: ConstructorParameterPrerequisite | Any, call_node: astroid.Call) -> bool:
    if not isinstance(prereq, CallParameterPrerequisite):
        return True
    meets_req = _meets_parameter_set_requirement(
        call_node, prereq.with_set_call_parameter, prereq.without_set_call_parameter
    )
    return meets_req


def _meets_parameter_set_requirement(
    call_node: astroid.Call, with_parameter: Mapping[str, Any] | None, without_parameter: Mapping[str, Any] | None
) -> bool:
    kwargs = extract_call_arguments_from_node(call_node, set_defaults=False)
    if with_parameter is not None:
        for key in with_parameter:
            if not kwargs.has(key) or kwargs.is_default_kwarg(key):
                return False
    if without_parameter is not None:
        for key in without_parameter:
            if kwargs.has(key) and not kwargs.is_default_kwarg(key):
                return False
    return True
