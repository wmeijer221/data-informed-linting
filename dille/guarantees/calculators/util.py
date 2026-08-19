from dille.astroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.guarantees.calculator import GuaranteeCalculationContext


def get_target_from_previous_or_self(context: GuaranteeCalculationContext):
    if context.guarantee.has_variable("from_previous"):
        previous = context.guarantee.get_variable("from_previous")
        target_call = context.call_tracer.get_last_call_of_type(context.node, previous)
        target_kwargs = build_enriched_kwargs_from_call(target_call, context.data_tracer)
        target = context.guarantee.get_variable("previous_target")
    else:
        target_call = context.node
        target_kwargs = context.kwargs
        target = context.guarantee.get_variable("target")
    target = target_kwargs.get(target)
    return target
