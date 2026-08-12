from numbers import Number
from typing import Any, Tuple

import numpy
from scipy import stats

# TODO: Move this somewhere where it makes sense.


def safe_is_nan(ele: Any) -> bool:
    try:
        isnan = numpy.isnan(ele)
        return isnan
    except Exception:
        return False


def aggregate_t_test(mean1: Number, std1: Number, n1: Number, mean2: Number, std2: Number, n2: Number) -> Tuple[Number, Number]:
    """
    Performs a t-test using precomputed aggregate
    statistics and returns the results.
    """

    se1 = std1**2 / n1
    se2 = std2**2 / n2
    se = se1 + se2
    if se != 0:
        t_stat = (mean1 - mean2) / numpy.sqrt(se)
    else:
        t_stat = 0

    df_num = se**2
    df_den = (se1**2) / (n1 - 1) + (se2**2) / (n2 - 1)
    if df_den != 0:
        df = df_num / df_den
        p_value = 2 * stats.t.sf(abs(t_stat), df)
    else:
        p_value = 1

    return t_stat, p_value
