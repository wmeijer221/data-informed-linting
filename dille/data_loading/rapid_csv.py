from collections.abc import Mapping, Callable
import logging
from pathlib import Path
from io import StringIO

import astroid
import pandas as pd

from dille.config import ConfigKeys, get_setting
from dille.data_loading.sampling.rapid_csv_sampler import RapidCsvSampler


logger = logging.getLogger(__name__)


def pandas_read_csv(call_node: astroid.Call) -> pd.DataFrame:
    arg_options = ["filepath_or_buffer"]
    args = [arg.value for arg in call_node.args]
    kwargs = {kw.arg: kw.value.value for kw in call_node.keywords}

    filepath = kwargs[arg_options[0]] if len(args) == 0 else args[0]
    filepath = Path(filepath).absolute()

    rapid_csv = RapidCsvSampler(filepath, with_header=True)
    sample_size = get_setting(ConfigKeys.SampleSize)
    estimated_rows = rapid_csv.get_estimated_rows()
    if estimated_rows > sample_size:
        sample = rapid_csv.sample_csv(
            sample_size, parse_to_csv=False, sample_less_if_necessary=True)
        # TODO: refactor this to something more efficient that doesn't join the string first.
        data = StringIO("\n".join(sample))
        df = pd.read_csv(data, header=0)
    else:
        logger.info('Estimated number of datapoints is lower than requested sample ' +
                    f"({estimated_rows} < {sample_size}). Loading entire dataset instead.")
        df = pd.read_csv(filepath)

    if len(df) != sample_size:
        logger.warning(
            f"The requested and received sample size are different ({sample_size} != {len(df)}).")

    return df


__SUPPORTED_RAPID_CSV: Mapping[str, Callable[[astroid.Call], pd.DataFrame]] = {
    "pandas.read_csv": pandas_read_csv}


def get_loader_from_key(key: str) -> Callable[[astroid.Call], pd.DataFrame]:
    return __SUPPORTED_RAPID_CSV[key]
