from collections.abc import Callable

import astroid
import pandas as pd


def load_from_any(call_node: astroid.Call) -> pd.DataFrame:
    pass


def get_loader_from_key(_: str) -> Callable[[astroid.Call], pd.DataFrame]:
    return load_from_any
