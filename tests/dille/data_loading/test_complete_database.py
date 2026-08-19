"""Class which test ChainIndexingPandasChecker."""

import pandas as pd

from dille.astroid.kwargs.function_interface import get_function_interface
from dille.astroid.kwargs.kwargs import Kwargs, build_kwargs_from_call
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.data_loading.csv_loaders.complete_dataset import CompleteDatasetCalculator
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.util.importing.dynamic_imports import import_method
from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.ast_node_finder import find_node, string_match


class TestCompleteDatabaseLoader:
    """Class which test hainIndexingPandasChecker."""

    def test_pandas_read_csv_returned_shape(self):
        tree = load_data_based_script_as_ast("pd_load_data", ["numeric_uniform_dataset"])
        function_id = "pandas.read_csv"
        read_csv_call_expr = find_node(tree.body, is_included_filter=string_match(function_id))
        func = import_method(function_id)
        func_interface = get_function_interface(func)
        kwargs = build_kwargs_from_call(read_csv_call_expr.value, func_interface, True)
        config = DatasetApiConflictCheckerConfig()
        csv_loader = CompleteDatasetCalculator(config)
        context = _guarantee_factory(config, kwargs)
        df = csv_loader.load_dataframe(context=context)
        all_data_is_numeric = all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
        assert all_data_is_numeric
        assert df.shape[0] == 10000
        assert df.shape[1] == 100


def _guarantee_factory(config: DatasetApiConflictCheckerConfig, kwargs: Kwargs) -> GuaranteeCalculationContext:
    guar = GuaranteeCalculationContext(
        node=None,  # type: ignore
        property_resolver=None,  # type: ignore
        property_name=None,  # type: ignore
        output_idx=None,
        target_column=None,
        config=config,
        call_tracer=None,  # type: ignore
        data_tracer=None,  # type: ignore
        guarantee=None,  # type: ignore
        kwargs=kwargs,  # type: ignore
        name_resolver=None,  # type: ignore
    )
    return guar
