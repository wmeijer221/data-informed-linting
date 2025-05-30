import astroid
from collections.abc import Sequence

from dille.definitions.definition import Definition
from dille.definitions.prerequisites.parameter_prerequisite import ConstructorParameterPrerequisite
from dille.tracing.call_tracer import CallTracer
from dille.util.astroid.call_interface import extract_call_arguments_from_node


def meets_constructor_requirement(
    definition: ConstructorParameterPrerequisite | Definition,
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
    if not isinstance(definition, ConstructorParameterPrerequisite):
        return True

    constructor = call_tracer.get_constructor_of(call_node)
    if constructor is None:
        return True
    kwargs = extract_call_arguments_from_node(constructor)

    if definition.with_constructor_parameter is not None:
        for keyword, prerequisite in definition.with_constructor_parameter.items():
            value = kwargs.get_const(keyword)
            is_sequence = isinstance(prerequisite,  Sequence)
            if is_sequence and value not in prerequisite:
                return False
            elif not is_sequence and value != prerequisite:
                return False

    if definition.without_constructor_parameter is not None:
        for keyword, prerequisite in definition.without_constructor_parameter.items():
            value = kwargs.get_const(keyword)
            is_sequence = isinstance(prerequisite,  Sequence)
            if is_sequence and value in prerequisite:
                return False
            elif not is_sequence and value == prerequisite:
                return False
            if value == prerequisite:
                return False

    return True
