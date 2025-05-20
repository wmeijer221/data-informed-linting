import datetime
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import os


from dille.tracing.data_tracing.data_tracer import DataTracer, Data
from dille.tracing.data_tracing.properties.property import DataProperty
from dille.tracing.data_tracing.properties.property_container import PropertyContainer


logger = logging.getLogger(__name__)


DEFAULT_PATH_FORMAT = "data_trace_{}.json"


def numpy_type_serializer(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.bool_)):
        return bool(obj)


def pandas_type_serializer(obj):
    if isinstance(obj, pd.Series):
        return list(obj)
    elif isinstance(obj, pd.Index):
        return list(obj)


def dille_serializer(obj):
    # Dille-specific
    if isinstance(obj, Data):
        return obj.properties
    elif isinstance(obj, PropertyContainer):
        return obj._properties
    elif isinstance(obj, DataProperty):
        return obj.value

    # Third-party packages
    package = type(obj).__module__.split(".")[0]
    if package == "numpy":
        return numpy_type_serializer(obj)
    elif package == "pandas":
        return pandas_type_serializer(obj)

    # Fallback
    obj = f"Could not parse object of type {type(obj)}, so we skipped it."
    logger.error(obj)
    return obj


def save_data_state_to_file(data_state: DataTracer, directory: Path, filename_format: str = DEFAULT_PATH_FORMAT):
    """
    Parses the current state of the provided `DataTracer` to a `JSON` file.
    The file name is timestamped.
    """
    fname = datetime.datetime.now().strftime("%d_%m_%Y__%H_%M_%S")
    fname = filename_format.format(fname)
    output_path = directory.joinpath(fname)

    j_data = json.dumps(data_state._data, default=dille_serializer, indent=4)

    os.makedirs(directory, exist_ok=True)
    with open(output_path, "w+", encoding="utf-8") as output_file:
        output_file.write(j_data)

    return output_path
