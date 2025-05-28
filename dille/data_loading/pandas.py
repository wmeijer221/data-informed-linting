"""
Implements the supported data loading methods for the pandas library.
"""

from collections.abc import Mapping, Callable

import astroid
import pandas as pd

from dille.config import ConfigKeys, get_setting


def pandas_read_csv(call_node: astroid.Call) -> pd.DataFrame:
    """Loads the df using pandas load_csv"""
    # NOTE: At this point, I assume everything that's entered is a constant primitive.
    args = [arg.value for arg in call_node.args]
    kwargs = {kw.arg: kw.value.value for kw in call_node.keywords}
    df: pd.DataFrame = pd.read_csv(*args, **kwargs)
    sample_size = get_setting(ConfigKeys.SampleSize)
    sample_size = min(sample_size, len(df))
    df.sample(sample_size)
    return df

def sklearn_test_split(call_node: astroid.Call):
    pass


__SUPPORTED_PANDAS: Mapping[str, Callable[[astroid.Call], pd.DataFrame]] = {"pandas.read_csv": pandas_read_csv}


def get_loader_from_key(key: str) -> Callable[[astroid.Call], pd.DataFrame]:
    return __SUPPORTED_PANDAS[key]
