from collections.abc import Sequence

import astroid.nodes as nodes

from dille.guarantees.calculator import GuaranteeCalculationContext


# TODO: This is a utility, not a calculator; move it out of the calculators package (#98).
def get_target_from_previous_or_self(
    context: GuaranteeCalculationContext,
    *,
    target: str,
    previous_target: str | None = None,
    from_previous: Sequence[str] | None = None,
):
    if from_previous is not None:
        if previous_target is None:
            raise ValueError("previous_target is required when from_previous is provided")
        previous = from_previous
        if not isinstance(context.node, nodes.Call):
            raise TypeError("Expected nodes.Call, received", type(context.node))
        target_call = context.state.call_tracer.get_last_call_of_type(context.node, previous)
        if not isinstance(target_call, nodes.Call):
            raise TypeError("Expected nodes.Call, received", type(target_call))
        target_kwargs = context.state.node_kwarg_resolver.get(target_call)
        input_name = previous_target
    else:
        target_kwargs = context.state.node_kwarg_resolver.get(context.node)
        input_name = target
    argument = target_kwargs.get_node(keyword=input_name)
    return argument
