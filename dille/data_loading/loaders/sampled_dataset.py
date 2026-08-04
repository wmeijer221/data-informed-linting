import logging
from pathlib import Path

import pandas as pd

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.astroid.kwargs import Kwargs
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator

logger = logging.getLogger(__name__)


class SampledDatasetCalculator(BasePandasReadCSVPropertyCalculator):
    KEY = "sampled_dataset"

    def __init__(self, config: DatasetApiConflictCheckerConfig, random_state: int | None = None):
        super().__init__(config)
        self._random_state = random_state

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
        filepath = Path(filepath).absolute()

        # We assume there's a header.
        df = pd.read_csv(filepath, header=0)
        df = df.sample(n=self._config.sample_size, replace=False, random_state=self._random_state)

        return df
