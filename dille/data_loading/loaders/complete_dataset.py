import logging
from pathlib import Path

import pandas as pd

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.exceptions.dille_exception import DilleException
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext

logger = logging.getLogger(__name__)


class CompleteDatasetCalculator(BasePandasReadCSVPropertyCalculator):
    KEY = "complete_dataset"

    def _pandas_read_csv(self, context: GuaranteeCalculationContext) -> pd.DataFrame:
        filepath = context.kwargs.get_const(keyword="filepath_or_buffer")
        if not isinstance(filepath, str):
            raise DilleException(f"Cannot load file from non-string: {filepath}")
        filepath = Path(filepath).absolute()

        # TODO: This only works when the csv is UTF-8 encoded. It crashes otherwise.
        try:
            # We assume there's a header.
            df = pd.read_csv(filepath, header=0)
        except UnicodeDecodeError as ex:
            raise DilleNotImplementedError("No support for files with a different encoding than UTF-8.") from ex

        return df
