from dille.guarantees.calculators.basics import inherit_property
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.properties.property_helper import NoSuchProperty


def no_hasna_with_invalid_input(context: GuaranteeCalculationContext) -> bool:
    series = context.kwargs.get('arg')
    is_parseable_to_numeric = context.property_helper.get_property_unsafe(
        series, 'is_parseable_to_numeric')
    if not isinstance(is_parseable_to_numeric, NoSuchProperty):
        return is_parseable_to_numeric
    return False


def hasna_nunique(context: GuaranteeCalculationContext) -> int:
    prop = inherit_property(context)
    df_self = context.kwargs.get('self')
    hasna = context.property_helper.get_property_unsafe(
        df_self, 'hasna', context.target_column)
    if hasna:
        val = context.kwargs.get_const('value')
        vc = context.property_helper.get_property_unsafe(
            df_self, 'value_counts', context.target_column)
        if val not in vc:
            prop += 1
    return prop
