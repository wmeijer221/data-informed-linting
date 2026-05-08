"""Class which test ChainIndexingPandasChecker."""

import astroid
import pandas as pd

from dille.astroid.kwargs import extract_call_arguments
from dille.astroid.function_interface import get_function_interface
from dille.util.dynamic_imports import import_object
from dille.data_loading.loaders.complete_dataset import PandasReadCSVCompleteDatasetLoader

from tests.resources.resource_management import (
    load_data_based_script,
)


class TestCompleteDatabaseLoader:
    """Class which test hainIndexingPandasChecker."""

    def test_pandas_read_csv_returned_shape(self):
        pycode, pycode_path = load_data_based_script("pd_load_data", ["numeric_uniform_dataset"])
        tree = astroid.parse(pycode, path=pycode_path)
        call = tree.body[1].value
        func = import_object("pandas.read_csv")
        func_interface = get_function_interface(func)
        kwargs = extract_call_arguments(call, func_interface, True)
        csv_loader = PandasReadCSVCompleteDatasetLoader()
        df = csv_loader.pandas_read_csv(context=None, kwargs=kwargs)
        all_data_is_numeric = all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
        assert all_data_is_numeric
        assert df.shape[0] == 10000
        assert df.shape[1] == 100
