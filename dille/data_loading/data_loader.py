from collections.abc import Mapping
from pathlib import Path
from typing import Type

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.util.importing.dynamic_imports import load_subclasses_from_folder

_CSV_DATA_LOADERS: Mapping[str, Type[BasePandasReadCSVPropertyCalculator]] = {
    ConcretePandasLoaderType.KEY: ConcretePandasLoaderType
    for ConcretePandasLoaderType in load_subclasses_from_folder(
        folder_path=Path(__file__).parent.joinpath("csv_loaders"), base_class=BasePandasReadCSVPropertyCalculator
    )
}


def get_csv_loader_from_config(
    config: DatasetApiConflictCheckerConfig,
) -> BasePandasReadCSVPropertyCalculator:
    if config.data_backend in _CSV_DATA_LOADERS:
        Loader = _CSV_DATA_LOADERS[config.data_backend]
        data_loader = Loader(config)
        return data_loader
    raise NotImplementedError(f"Could not find data backend for {config.data_backend}")
