"""
Resolves the parsing options of a `pandas.read_csv` call, which the loaders pass on to `pandas.read_csv` so that they
read the dataset like the call does.
"""

import logging
from collections.abc import Collection
from typing import Any

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.astroid_tools.kwargs.util import get_literal
from dille.tracing.data_tracer import DataTraceException

logger = logging.getLogger(__name__)

# The file path is resolved by the loaders themselves, as they need it to locate the dataset.
_FILE_PATH_ARGUMENT = "filepath_or_buffer"
# The parsing options that loaders respect. They are limited to basic options that determine the separator, the header,
# the columns, the index, the encoding, and the column types of the file.
SUPPORTED_PARSING_OPTIONS = ("sep", "delimiter", "header", "names", "index_col", "usecols", "encoding", "dtype")


def get_parsing_options(
    kwargs: EnrichedKwargs,
    *,
    supported_options: Collection[str] = SUPPORTED_PARSING_OPTIONS,
) -> dict[str, Any]:
    """
    Resolves the parsing options that the reading call sets explicitly, as keyword arguments for `pandas.read_csv`.
    As a best effort, options that are not supported, or whose values are not literals (also when assigned to a
    variable), are left out with a warning, so that `pandas.read_csv` uses its defaults for them instead.
    """
    options = dict()
    for keyword in kwargs.keywords():
        if keyword == _FILE_PATH_ARGUMENT or kwargs.is_default_kwarg(keyword=keyword):
            continue
        if keyword not in supported_options:
            logger.warning(
                f"Ignoring the parsing option {keyword!r} of `pandas.read_csv`, which is not supported; "
                f"the dataset is loaded with its default instead. Supported options are {list(supported_options)}."
            )
            continue
        try:
            options[keyword] = get_literal(kwargs, keyword=keyword)
        except (TypeError, DataTraceException) as ex:
            logger.warning(
                f"Ignoring the parsing option {keyword!r} of `pandas.read_csv`, whose value could not be resolved "
                f"statically; the dataset is loaded with its default instead. Reason: {ex!r}"
            )
    return options
