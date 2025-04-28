from collections.abc import Callable

import astroid
import pandas as pd


def load_from_any(call_node: astroid.Call) -> None:
    """When everything is precomputed, we don't need to load anything."""
    return None


def get_loader_from_key(_: str) -> Callable[[astroid.Call], pd.DataFrame]:
    return load_from_any
