from collections.abc import Mapping, Sequence
from typing import Any

import astroid

from dille.definitions.prerequisites.parameter_prerequisite import (
    ConstructorParameterPrerequisite,
    CallParameterPrerequisite,
)
from dille.tracing.call_tracer import CallTracer
from dille.util.astroid.call_interface import extract_call_arguments_from_node, Kwargs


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
        raise ValueError(f"Call {call_node} has no associated constructor")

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
        call_node, prereq.with_call_parameter, prereq.without_call_parameter)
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


def _meets_set_to_prerequisite(kwargs: Kwargs, keyword: str, prerequisite: Any):
    value = kwargs.get_const(keyword)
    is_sequence = isinstance(
        prerequisite, Sequence) and not isinstance(prerequisite, str)
    if is_sequence and value not in prerequisite:
        return False
    elif not is_sequence and value != prerequisite:
        return False
    return True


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
        raise ValueError(f"Call {call_node} has no associated constructor")
    meets_req = _meets_parameter_set_requirement(
        constructor, prereq.with_set_constructor_parameter, prereq.without_set_constructor_parameter
    )
    return meets_req


def meets_parameter_set_requirement(
    prereq: ConstructorParameterPrerequisite | Any,
    call_node: astroid.Call
) -> bool:
    if not isinstance(prereq, CallParameterPrerequisite):
        return True
    meets_req = _meets_parameter_set_requirement(
        call_node, prereq.with_set_call_parameter, prereq.without_set_call_parameter)
    return meets_req


def _meets_parameter_set_requirement(
        call_node: astroid.Call,
        with_parameter: Mapping[str, Any] | None,
        without_parameter: Mapping[str, Any] | None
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
