import numpy
from scipy import stats

from pandas import Series, DataFrame

from dille.guarantees.calculators.shadow_properties.annotations import shadow_property
from dille.guarantees.calculators.shadow_properties.helper import preprocess_for_numerical_operation


@shadow_property(is_numerical=True)
def skew(data: Series):
    return stats.skew(data)


@shadow_property(is_numerical=True)
def l2_norm(data: Series):
    return numpy.linalg.norm(data)


@shadow_property(is_numerical=True)
def shapiro(data: Series):
    return stats.shapiro(data)


@shadow_property(is_numerical=True)
def anderson(data: Series):
    return stats.anderson(data)


@shadow_property(is_numerical=True, with_dataset=True)
def pearson(data: Series, dataset: DataFrame):
    prop = dict()
    for col in data.columns:
        other_data = preprocess_for_numerical_operation(
            dataset[col])
        prop[col] = data.corr(other_data, method='pearson')
    return prop


@shadow_property(is_numerical=True, with_dataset=True)
def spearman(data: Series, dataset: DataFrame):
    prop = dict()
    for col in data.columns:
        other_data = preprocess_for_numerical_operation(
            dataset[col])
        prop[col] = data.corr(other_data, method='spearman')
    return prop


@shadow_property(is_numerical=True, with_dataset=True)
def kendall(data: Series, dataset: DataFrame):
    prop = dict()
    for col in data.columns:
        other_data = preprocess_for_numerical_operation(
            dataset[col])
        prop[col] = data.corr(other_data, method='kendall')
    return prop
