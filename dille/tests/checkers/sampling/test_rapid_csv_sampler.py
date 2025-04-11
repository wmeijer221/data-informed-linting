"""Class which test ChainIndexingPandasChecker."""

from pathlib import Path
import pandas as pd
import astroid

from dille.checkers.sampling.rapid_csv_sampler import RapidCsvSampler
from dille.checkers.data_loaders.rapid_csv import pandas_read_csv


class TestTestDatasetRead:
    """Class which test hainIndexingPandasChecker."""

    def test_sampler(self):
        path = Path(r"./dille/tests/resources/data/my_data.csv").absolute()
        sampler = RapidCsvSampler(path, True)
        sample_size = 385
        sample = sampler.sample_csv(sample_size=sample_size)
        sample = list(sample)
        header = sample[0]
        data = sample[1:]
        df = pd.DataFrame(data, columns=header)
        assert all(t == object for t in df.dtypes)

    def test_pandas_read_csv(self):
        pycode = """pandas.read_csv(r"./dille/tests/resources/data/my_data.csv")"""
        tree = astroid.parse(pycode)
        call = tree.body[0].value
        df = pandas_read_csv(call)
        assert all(pd.api.types.is_integer_dtype(t) for t in df.dtypes)
