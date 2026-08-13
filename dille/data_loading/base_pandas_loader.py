from typing import Any

import pandas as pd

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import PropertyCalculator


class BasePandasReadCSVPropertyCalculator:
    KEY = ""

    def __init__(self, config: DatasetApiConflictCheckerConfig) -> None:
        self._config = config
        if self.KEY == "":
            raise DilleException("The `KEY` attribute must be set by classes inheriting `BasePandasLoader`.")
        self._data_frame = None

    def load_dataframe(self, context: GuaranteeCalculationContext) -> pd.DataFrame:
        # TODO: We must rethink whether passing the entire context is necessary.
        # All loaders exclusively use the kwargs, so the interface is too broad.
        if self._data_frame is None:
            self._data_frame = self._pandas_read_csv(context)
        return self._data_frame

    def _pandas_read_csv(self, context: GuaranteeCalculationContext) -> pd.DataFrame:
        raise DilleNotImplementedError("`BasePandasLoader` need to implement `pandas_read_csv`")

    def calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        if self._data_frame is None:
            raise DilleException("`load_dataframe` must be called before `calculate`")
        prop = calculator(context, self._data_frame)
        return prop
