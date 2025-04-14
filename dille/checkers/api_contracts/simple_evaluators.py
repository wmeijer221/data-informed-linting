"""
Implements a set of basic preconditions that can be reused in other API contracts.
"""

import pandas as pd
from scipy.stats import chisquare

from dille.checkers.properties.dataset_properties import DatasetProperties
from dille.checkers.properties.supported import PropertyKey
from dille.config import get_setting, ConfigKeys


# TODO: Make the threshold configurable.
L2_SCALE_THRESHOLD = 10


def scale_is_equal(properties: DatasetProperties) -> bool:
    l2_norms = properties[PropertyKey.L2Norms]
    mn = min(l2_norms)
    mx = max(l2_norms)
    ratio = mx / mn
    low_enough = ratio < L2_SCALE_THRESHOLD
    return low_enough


def range_is_equal(properties: DatasetProperties) -> bool:
    minima: pd.DataFrame = properties[PropertyKey.Min]
    same_minimum = all(mn == minima.iloc[0] for mn in minima.iloc[1:])
    maxima: pd.DataFrame = properties[PropertyKey.Max]
    same_maximum = all(mx == maxima.iloc[0] for mx in maxima.iloc[1:])
    same_range = same_minimum and same_maximum
    return same_range


def has_class_imbalance(properties: DatasetProperties) -> bool:
    """
    Checks if the classes in the dataset are uniformly distributed using
    chi-square based on the total number of samples (i.e., not a ratio).
    """
    value_counts = properties[PropertyKey.ValueCounts]
    observed = value_counts.values
    expected = [sum(observed) / len(observed)] * len(observed)
    _, p_value = chisquare(observed, f_exp=expected)
    max_p_value = get_setting(ConfigKeys.PValue)
    is_imbalanced = p_value < max_p_value
    return is_imbalanced
