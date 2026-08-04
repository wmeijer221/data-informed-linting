"""Class which test ChainIndexingPandasChecker."""

import astroid
import pandas as pd
from scipy.stats import chisquare

from dille.astroid.kwargs import extract_call_arguments
from dille.astroid.function_interface import get_function_interface
from dille.util.dynamic_imports import import_object
from dille.data_loading.loaders.rapid_csv import RapidCSVCalculator
from dille.data_loading.loaders.sampling.rapid_csv_sampler import RapidCsvSampler
from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig

from tests.resources.resource_management import (
    get_dataset_path,
    load_data_based_script_and_path,
)


class TestTestDatasetRead:
    """Class which test hainIndexingPandasChecker."""

    def test_sampler_returned_shape(self):
        path = get_dataset_path("numeric_uniform_dataset")
        sampler = RapidCsvSampler(path, True)
        sample_size = 400
        sample = sampler.sample_csv(sample_size=sample_size)
        sample = list(sample)
        header = sample[0]
        data = sample[1:]
        df = pd.DataFrame(data, columns=header)
        assert all(t == object for t in df.dtypes)
        margin_of_error = 10
        assert df.shape[0] >= sample_size - margin_of_error
        assert df.shape[1] == 100

    def test_pandas_read_csv_returned_shape(self):
        pycode, pycode_path = load_data_based_script_and_path("pd_load_data", ["numeric_uniform_dataset"])
        tree = astroid.parse(pycode, path=pycode_path)
        call = tree.body[1].value
        func = import_object("pandas.read_csv")
        func_interface = get_function_interface(func)
        kwargs = extract_call_arguments(call, func_interface, True)
        sample_size = 385
        config = DatasetApiConflictCheckerConfig(sample_size=385)
        csv_loader = RapidCSVCalculator(config)
        df = csv_loader.load_dataframe(context=None, kwargs=kwargs)
        all_data_is_numeric = all(pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
        assert all_data_is_numeric
        margin_of_error = 10
        assert df.shape[0] >= sample_size - margin_of_error
        assert df.shape[1] == 100

    def test_read_csv_returned_distribution(self):
        path = get_dataset_path("binary_labels")
        sample_size = 400

        # We use runs because the feature involves randomness, making this a flaky test.
        # Doing multiple runs makes it less flaky.
        pass_count = 0
        runs = 30

        for _ in range(runs):
            sampler = RapidCsvSampler(path, with_header=True)
            sample = sampler.sample_csv(sample_size=sample_size)
            sample = list(sample)
            header = sample[0]
            data = sample[1:]
            df = pd.DataFrame(data, columns=header)

            expected = df.shape[0] / 2
            expected = [expected, expected]

            vc = df.value_counts()
            _, p_value = chisquare(vc, expected)
            if p_value >= 0.03:
                pass_count += 1

        pass_ratio = pass_count / runs
        assert pass_ratio > 0.90
