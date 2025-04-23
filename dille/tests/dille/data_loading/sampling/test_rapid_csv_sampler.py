"""Class which test ChainIndexingPandasChecker."""

import pandas as pd
import astroid

from dille.data_loading.rapid_csv import pandas_read_csv
from dille.data_loading.sampling.rapid_csv_sampler import RapidCsvSampler
from dille.tests.resources.resource_management import get_dataset_path, load_data_based_script


class TestTestDatasetRead:
    """Class which test hainIndexingPandasChecker."""

    def test_sampler(self):
        path = get_dataset_path("numeric_uniform_dataset")
        sampler = RapidCsvSampler(path, True)
        sample_size = 385
        sample = sampler.sample_csv(sample_size=sample_size)
        sample = list(sample)
        header = sample[0]
        data = sample[1:]
        df = pd.DataFrame(data, columns=header)
        assert all(t == object for t in df.dtypes)
        margin_of_error = 10
        assert df.shape[0] >= sample_size - margin_of_error
        assert df.shape[1] == 100

    def test_pandas_read_csv(self):
        pycode = load_data_based_script(
            "pd_load_data", ["numeric_uniform_dataset"])
        tree = astroid.parse(pycode)
        call = tree.body[1].value
        df = pandas_read_csv(call)
        all_data_is_numeric = all(
            pd.api.types.is_numeric_dtype(t) for t in df.dtypes)
        assert all_data_is_numeric
        margin_of_error = 10
        assert df.shape[0] >= 385 - margin_of_error
        assert df.shape[1] == 100
