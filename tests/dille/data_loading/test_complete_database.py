"""Class which test ChainIndexingPandasChecker."""

import pandas as pd

from dille.astroid.function_interface import get_function_interface
from dille.astroid.kwargs import extract_call_arguments
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.loaders.complete_dataset import CompleteDatasetCalculator
from dille.util.importing.dynamic_imports import import_object
from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.ast_node_finder import find_node, string_match


class TestCompleteDatabaseLoader:
    """Class which test hainIndexingPandasChecker."""

    def test_pandas_read_csv_returned_shape(self):
        tree = load_data_based_script_as_ast("pd_load_data", ["numeric_uniform_dataset"])
        function_id = "pandas.read_csv"
        read_csv_call_expr = find_node(tree.body, is_included_filter=string_match(function_id))
        func = import_object(function_id)
        func_interface = get_function_interface(func)
        kwargs = extract_call_arguments(read_csv_call_expr.value, func_interface, True)
        config = DatasetApiConflictCheckerConfig()
        csv_loader = CompleteDatasetCalculator(config)
        df = csv_loader.load_dataframe(context=None, kwargs=kwargs)
        all_data_is_numeric = all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
        assert all_data_is_numeric
        assert df.shape[0] == 10000
        assert df.shape[1] == 100
