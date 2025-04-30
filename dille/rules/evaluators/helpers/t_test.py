from collections.abc import Sequence
from numbers import Number
import numpy
from scipy import stats
from typing import Tuple


def many_column_aggregate_t_test(
    means1, stds1, n1: Number, means2, stds2, n2: Number
) -> Sequence[Tuple[Number, Number]]:
    """
    Performs a column-wise t-test using precomputed aggregate
    statistics and returns the results.
    """
    results = list()
    for mean1, std1, mean2, std2 in zip(means1, stds1, means2, stds2):
        t_stat, p_value = aggregate_t_test(mean1, std1, n1, mean2, std2, n2)
        entry = (t_stat, p_value)
        results.append(entry)
    return results


def aggregate_t_test(
    mean1: Number, std1: Number, n1: Number, mean2: Number, std2: Number, n2: Number
) -> Tuple[Number, Number]:
    """
    Performs a t-test using precomputed aggregate
    statistics and returns the results.
    """
    se1 = std1**2 / n1
    se2 = std2**2 / n2
    t_stat = (mean1 - mean2) / numpy.sqrt(se1 + se2)

    df_num = (se1 + se2) ** 2
    df_den = (se1**2) / (n1 - 1) + (se2**2) / (n2 - 1)
    df = df_num / df_den

    p_value = 2 * stats.t.sf(abs(t_stat), df)

    return t_stat, p_value
