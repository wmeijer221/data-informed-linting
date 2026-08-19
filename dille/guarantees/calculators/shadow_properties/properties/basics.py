from pandas import DataFrame, Series

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import CalculatorType, shadow_property
from dille.util.serialization.pandas_object_proxy import build_pandas_object_proxy_from


@shadow_property(rule_type=CalculatorType.SeriesOrDataFrame, with_context=True)
def columns(data: DataFrame | Series, context: GuaranteeCalculationContext):
    if context.target_column is not None:
        cols = [context.target_column]
    else:
        # Please don't make this a `PandasObjectProxy`, it will mess up
        # the internals of `dille` as that assumes we can just use it
        # as an iterator.
        cols = list(data.columns)
    return cols


@shadow_property(rule_type=CalculatorType.SeriesOrDataFrame)
def shape(data: DataFrame | Series):
    return data.shape


@shadow_property(rule_type=CalculatorType.SeriesOrDataFrame)
def row_count(data: DataFrame | Series):
    # TODO: This is currently based on the sample, which is always lower than the actual amount.
    return data.shape[0]


@shadow_property(rule_type=CalculatorType.SeriesOrDataFrame)
def column_count(data: DataFrame | Series):
    return data.shape[1]


@shadow_property()
def dtype(data: Series):
    return data.dtype.name


@shadow_property()
def nunique(data: Series):
    return data.nunique()


@shadow_property()
def unique(data: Series):
    return data.unique()


@shadow_property()
def hasna(data: Series):
    return data.hasnans


@shadow_property(is_numerical=True)
def value_counts(data: Series):
    prop = data.value_counts()
    prop = build_pandas_object_proxy_from(prop)
    return prop


@shadow_property(is_numerical=True)
def mean(data: Series):
    return data.mean()


@shadow_property(is_numerical=True)
def median(data: Series):
    return data.median()


@shadow_property(is_numerical=True)
def q25(data: Series):
    return data.quantile(0.25)


@shadow_property(is_numerical=True)
def q75(data: Series):
    return data.quantile(0.75)


@shadow_property(is_numerical=True)
def std(data: Series):
    return data.std()


@shadow_property(is_numerical=True)
def variance(data: Series):
    return data.var()


@shadow_property(is_numerical=True)
def sum(data: Series):
    return data.sum()


@shadow_property(is_numerical=True)
def min(data: Series):
    return data.min()


@shadow_property(is_numerical=True)
def max(data: Series):
    return data.max()
