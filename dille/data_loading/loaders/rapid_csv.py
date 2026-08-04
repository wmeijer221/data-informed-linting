import logging
from pathlib import Path
from io import StringIO

import pandas as pd

from dille.astroid.kwargs import Kwargs
from dille.data_loading.loaders.sampling.rapid_csv_sampler import RapidCsvSampler
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.util.depricated import dille_deprecated
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator

logger = logging.getLogger(__name__)


# TODO: delete this.
@dille_deprecated("Use `SampledDatasetCalculator` instead.")
class RapidCSVCalculator(BasePandasReadCSVPropertyCalculator):
    KEY = "rapid_csv"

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

        rapid_csv = RapidCsvSampler(filepath, with_header=True)
        estimated_rows = rapid_csv.get_estimated_rows()
        sample_size = self._config.sample_size
        if estimated_rows > sample_size:
            sample = rapid_csv.sample_csv(sample_size, parse_to_csv=False, sample_less_if_necessary=True)
            # TODO: refactor this to something more efficient that doesn't join the string first.
            data = StringIO("\n".join(sample))
            df = pd.read_csv(data, header=0)
        else:
            logger.info(
                "Estimated number of datapoints is lower than requested sample "
                + f"({estimated_rows} < {sample_size}). Loading entire dataset instead."
            )
            df = pd.read_csv(filepath)

        if len(df) != sample_size:
            logger.warning(f"The requested and received sample size are different ({sample_size} != {len(df)}).")

        return df
