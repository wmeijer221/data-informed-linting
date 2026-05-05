from collections.abc import Callable

import pandas as pd

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.data_loading.loaders.rapid_csv import PandasReadCSVSampledLoader
from dille.data_loading.loaders.complete_dataset import PandasReadCSVCompleteDatasetLoader
from dille.data_loading.loaders.sampled_dataset import PandasReadCSVSampledDatasetLoader
from dille.data_loading.loaders.precomputed.loader import PrecomputedLoader


def get_loader_from_config(
    config: DatasetApiConflictCheckerConfig,
) -> Callable[[GuaranteeCalculationContext], pd.DataFrame]:
    match (config.data_backend):
        case "rapid_csv":
            loader = PandasReadCSVSampledLoader(config.sample_size)
            return loader.pandas_read_csv
        case "precomputed":
            loader = PrecomputedLoader(
                config.precompute_loader_type,
                config.global_precomputed_input_file_path,
                config.local_precomputed_properties_file_name_format,
            )
            return loader.load_dataset_properties
        case "complete_dataset":
            loader = PandasReadCSVCompleteDatasetLoader()
            return loader.pandas_read_csv
        case "sampled_dataset":
            loader = PandasReadCSVSampledDatasetLoader(config.sample_size)
            return loader.pandas_read_csv
        case _:
            raise NotImplementedError(f"Could not find data backend for {config.data_backend}")
