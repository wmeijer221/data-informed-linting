import logging
from pathlib import Path

import pandas as pd

from dille.astroid.kwargs import Kwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.exceptions.dille_exception import DilleException
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator

logger = logging.getLogger(__name__)


class CompleteDatasetCalculator(BasePandasReadCSVPropertyCalculator):
    KEY = "complete_dataset"

    def _pandas_read_csv(self, context: GuaranteeCalculationContext, kwargs: Kwargs | None = None) -> pd.DataFrame:
        # HACK: this method allows you to pass Kwargs. This is not necessary, and only really here to make unit tests simpler.

        if context:
            func_id = context.name_resolver.resolve(context.call_node)
            if func_id != "pandas.read_csv":
                raise NotImplementedError("There is no RapidCSV implementation for anything other than pandas.read_csv")
        else:
            logger.error("`PandasReadCSVLoader `is being used without `GuaranteeCalculationContext`; That should not happen.")

        kwargs = kwargs if kwargs else context.kwargs
        filepath = kwargs.get_const(key="filepath_or_buffer")
        if not isinstance(filepath, str):
            raise DilleException(f"Cannot load file from non-string: {filepath}")
        filepath = Path(filepath).absolute()

        # TODO: This only works when the csv is UTF-8 encoded. It crashes otherwise.
        try:
            # We assume there's a header.
            df = pd.read_csv(filepath, header=0)
        except UnicodeDecodeError:
            raise DilleNotImplementedError("No support for files with a different encoding than UTF-8.")

        return df
