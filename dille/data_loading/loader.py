"""
Stores the supported data loading methods.
"""

from collections.abc import Mapping, Callable
from typing import Any
from functools import partial

import astroid
import pandas as pd

from dille.config import get_config, ConfigKeys


class UnsupportedLoaderException(Exception):
    pass


def _get_loader_from_key(loader: Callable[[astroid.Call], pd.DataFrame], key: str):
    """
    Wrapper method for the loader method that raises a
    custom exception when loading fails for any reason.
    """
    try:
        return loader(key)
    except Exception as e:
        raise UnsupportedLoaderException(e)


def get_supported_loaders() -> Mapping[str, Callable[[astroid.Call], Any]]:
    config = get_config()

    data_backend = config[ConfigKeys.DataBackend.value]
    match (data_backend):
        case "pandas":
            from dille.data_loading.pandas import get_loader_from_key
        case "rapid_csv":
            # TODO: We need to extract a dataset size estimation from the sampler.
            # the number of data points is quite commonly used as a prerequisite.
            from dille.data_loading.rapid_csv import get_loader_from_key
        case "precomputed":
            from dille.data_loading.precomputed import get_loader_from_key
        case _:
            raise ValueError(f"Invalid data backend '{data_backend}'.")

    data_loader = partial(_get_loader_from_key, loader=get_loader_from_key)

    return data_loader
