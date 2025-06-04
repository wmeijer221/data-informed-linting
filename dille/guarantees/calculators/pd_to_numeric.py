from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.properties.property_helper import NoSuchProperty


def no_hasna_with_invalid_input(context: GuaranteeCalculationContext) -> bool:
    series = context.kwargs.get('arg')
    is_parseable_to_numeric = context.property_helper.get_property_unsafe(
        series, 'is_parseable_to_numeric')
    if not isinstance(is_parseable_to_numeric, NoSuchProperty):
        return is_parseable_to_numeric
    return False
