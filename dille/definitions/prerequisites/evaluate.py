import astroid

from dille.definitions.definition import Definition
from dille.tracing.call_tracing.object_call_tracer import ObjectCallTracer
from dille.definitions.prerequisites.parameter_prerequisite import ConstructorParameterPrerequisite


def meets_constructor_requirement(
    definition: ConstructorParameterPrerequisite | Definition,
    evaluated_ast_node: astroid.NodeNG,
    call_tracer: ObjectCallTracer,
) -> bool:
    """
    Evaluates whether the constructor prerequisite is met.
    For example, if some specific hyperparrameter needs to be set
    for the rule to be relevant.

    If there is no requirement, it is automatically met, but if
    there is a requirement that cannot be verified, it automatically
    fails to meet it.
    """
    if not isinstance(definition, ConstructorParameterPrerequisite) or definition.with_constructor_parameter is None:
        return True
    required_keywords = definition.with_constructor_parameter

    # TODO: Add option to 'meet the requirement' of the hyperparameter not being set.
    # Verifies the requirement.
    trace = call_tracer.get_trace_from_call(evaluated_ast_node)
    # TODO: Generalize this such that we can use it for non-constructor parameters?
    constructor = trace[0]
    observed_keywords = {kw.arg: kw for kw in constructor.keywords}

    for keyword, prerequisite in required_keywords.items():
        if keyword in observed_keywords:
            value = observed_keywords[keyword].value
            # TODO: This only supports constants, making it a source of false negatives.
            if isinstance(value, astroid.Const):
                observed_value = value.value
            else:
                return False
        else:
            observed_value = prerequisite.default

        if observed_value != prerequisite.required:
            return False

    return True
