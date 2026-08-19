import logging
import os
from pathlib import Path
from typing import Any, Tuple

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator

# from dille.astroid.kwargs.enriched_kwargs import build_enriched_kwargs_from_call
from dille.data_loading.precomputed.read_writer import get_read_writer
from dille.data_loading.precomputed.util import to_non_none_composite_key
from dille.guarantees.calculators.shadow import load_property_calculator

# from dille.tracing.data_tracer import DataTrace, DataTracer
from dille.util.serialization.object_proxy import ObjectProxy

# import astroid.nodes as nodes


logger = logging.getLogger(__name__)


class PrecomputeWriter:
    def __init__(
        self,
        file_type: str,
        global_precompute_path: Path | None,
        precomputed_properties_file_format: str,
    ):
        self._writer = get_read_writer(file_type)
        self._global_precompute_path = global_precompute_path
        self._precomputed_properties_file_format = precomputed_properties_file_format
        # NOTE: Yes, this must be a non-f-string. We're checking whether the string contains the template.
        if "{file_name}" not in self._precomputed_properties_file_format:
            raise KeyError("precomputed_properties_file_format must contain '{file_name}'")

    def write(self):
        calculator = load_property_calculator()
        csv_readers = calculator.get_csv_calculators()
        precomputed = self._collect_precomputed(csv_readers)
        if self._global_precompute_path is not None:
            self._write_to_global(precomputed)
        else:
            self._write_to_local(precomputed)

    def _collect_precomputed(self, csv_readers: list[BasePandasReadCSVPropertyCalculator]):
        """Grabs all cached properties and writes them to a file."""
        precomputed: dict[str, dict[Tuple[str | None, ...], Any]] = dict()
        for reader in csv_readers:
            dataset_key = reader.get_csv_file_name()
            if dataset_key not in precomputed:
                precomputed[dataset_key] = dict()

            cached_properties = reader.get_cache()
            for property_key, cached_property in cached_properties.items():
                property_key = to_non_none_composite_key(property_key)

                serialized_property = cached_property
                if isinstance(serialized_property, ObjectProxy):
                    serialized_property = serialized_property.to_dict()
                precomputed[dataset_key][property_key] = serialized_property
        return precomputed

    def _write_to_global(self, precomputed: dict):
        assert self._global_precompute_path is not None, type(self._global_precompute_path)
        logger.info(f"Writing global precomputed properties to {self._global_precompute_path}")
        os.makedirs(self._global_precompute_path.parent, exist_ok=True)
        if self._global_precompute_path is None:
            raise ValueError("_global_precompute_path cannot be None when writing to global")
        self._writer.write(self._global_precompute_path, precomputed)

    def _write_to_local(self, precomputed: dict):
        for dataset_file_name, data in precomputed.items():
            dataset_file_name = Path(dataset_file_name)
            prec_file_name = self._precomputed_properties_file_format.format(file_name=dataset_file_name.name)
            prec_file_name = dataset_file_name.parent.joinpath(prec_file_name)
            logger.info(f"Writing local precomputed properties to {prec_file_name}")
            self._writer.write(prec_file_name, data)
