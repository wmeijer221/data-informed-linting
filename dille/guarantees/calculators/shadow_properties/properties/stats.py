import numpy
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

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


@shadow_property(is_numerical=True)
def normaltest(data: Series):
    return stats.normaltest(data)


@shadow_property(is_numerical=True, with_dataset=True)
def pearson(data: Series, dataset: DataFrame):
    prop = dict()
    for col in dataset.columns:
        other_data = preprocess_for_numerical_operation(dataset[col])
        prop[col] = data.corr(other_data, method="pearson")
    return prop


@shadow_property(is_numerical=True, with_dataset=True)
def spearman(data: Series, dataset: DataFrame):
    prop = dict()
    for col in dataset.columns:
        other_data = preprocess_for_numerical_operation(dataset[col])
        prop[col] = data.corr(other_data, method="spearman")
    return prop


@shadow_property(is_numerical=True, with_dataset=True)
def kendall(data: Series, dataset: DataFrame):
    prop = dict()
    for col in dataset.columns:
        other_data = preprocess_for_numerical_operation(dataset[col])
        prop[col] = data.corr(other_data, method="kendall")
    return prop


@shadow_property(is_numerical=True)
def max_z_score(data: Series):
    mn = data.mean()
    _std = data.std()
    if _std == 0:
        max_z = 0
    else:
        z_scores = (data - mn) / _std
        max_z = z_scores.abs().max()
    return max_z


@shadow_property(is_numerical=True)
def kurtosis(data: Series):
    kurt = stats.kurtosis(data)
    return kurt


@shadow_property(is_numerical=True)
def max_mad_score(data: Series):
    """Median Absolute Deviation (MAD)"""
    median = data.median()
    median_error = (data - median).abs()
    mad = median_error.median()
    mad_scores = median_error / mad
    max_mad = mad_scores.max()
    return max_mad


@shadow_property(is_numerical=True, with_dataset=True)
def vif(data: Series, dataset: DataFrame):
    X = dataset.copy()
    X_with_const = add_constant(X)
    vif_data = DataFrame()
    vif_data["feature"] = X_with_const.columns
    vif_data["VIF"] = [variance_inflation_factor(X_with_const.values, i)
                       for i in range(X_with_const.shape[1])]
    vif_data = vif_data[vif_data['feature'] != 'const']
    return vif_data
