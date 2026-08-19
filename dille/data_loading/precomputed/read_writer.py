import json
import pickle
from pathlib import Path

from dille.util.serialization.pandas_and_numpy_type_encoder import PandasAndNumpyTypeEncoder


class PrecomputeReadWriter:
    def read(self, path: str | Path) -> dict: ...

    def write(self, path: str | Path, data: dict): ...


class JsonPrecomputeReadWriter(PrecomputeReadWriter):
    def read(self, path: str | Path) -> dict:
        with open(path, "r") as local_prec_file:
            data = json.loads(local_prec_file.read())
        return data

    def write(self, path: str | Path, data: dict):
        with open(path, "w+") as prec_file:
            j_data = json.dumps(data, cls=PandasAndNumpyTypeEncoder)
            prec_file.write(j_data)


class ParquetPrecomputeReadWriter(PrecomputeReadWriter):
    def read(self, path: str | Path) -> dict:
        with open(path, "rb") as local_prec_file:
            data = pickle.load(local_prec_file)
        return data

    def write(self, path: str | Path, data: dict):
        with open(path, "wb") as prec_file:
            pickle.dump(data, prec_file)


def get_read_writer(read_write_type: str) -> "PrecomputeReadWriter":
    """
    Factory method to get the correct `PrecomputeReadWriter` object
    """
    match (read_write_type):
        case "json":
            return JsonPrecomputeReadWriter()
        case "parquet":
            return ParquetPrecomputeReadWriter()
        case _:
            raise ValueError(f"Received unsupported read_writer_type {read_write_type}")
