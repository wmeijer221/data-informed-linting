from typing import Optional, Any

import pandas as pd

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.astroid.kwargs import Kwargs
from dille.guarantees.calculators.shadow_properties.annotations import PropertyCalculator
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.exceptions.dille_exception import DilleException


class BasePandasReadCSVPropertyCalculator:
    KEY = ""

    def __init__(self, config: DatasetApiConflictCheckerConfig) -> None:
        self._config = config
        if self.KEY == "":
            raise DilleException("The `KEY` attribute must be set by classes inheriting `BasePandasLoader`.")
        self._data_frame = None

    def load_dataframe(self, context: GuaranteeCalculationContext, kwargs: Optional[Kwargs] = None) -> pd.DataFrame:
        # TODO: Is the `kwargs` parameter actually necessary? I don't think we use it...
        if self._data_frame is None:
            self._data_frame = self._pandas_read_csv(context, kwargs)
        return self._data_frame

    def _pandas_read_csv(self, context: GuaranteeCalculationContext, kwargs: Optional[Kwargs] = None) -> pd.DataFrame:
        raise DilleNotImplementedError("`BasePandasLoader` need to implement `pandas_read_csv`")

    def calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        if self._data_frame is None:
            raise DilleException("`load_dataframe` must be called before `calculate`")
        prop = calculator(context, self._data_frame)
        return prop
