from pandas import Series, to_numeric

from dille.guarantees.calculators.shadow_properties.annotations import shadow_property


@shadow_property()
def is_parseable_to_numeric(data: Series):
    return ~to_numeric(data, errors="coerce").isna().all()
