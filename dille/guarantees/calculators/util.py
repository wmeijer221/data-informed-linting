from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.astroid.enriched_kwargs import extract_call_arguments_from_call


def get_target_from_previous_or_self(context: GuaranteeCalculationContext):
    if context.guarantee.has_variable("from_previous"):
        previous = context.guarantee.get_variable("from_previous")
        target_call = context.call_tracer.get_last_call_of_type(context.call_node, previous)
        target_kwargs = extract_call_arguments_from_call(target_call, context.data_tracer)
        target = context.guarantee.get_variable("previous_target")
    else:
        target_call = context.call_node
        target_kwargs = context.kwargs
        target = context.guarantee.get_variable("target")
    target = target_kwargs.get(target)
    return target
