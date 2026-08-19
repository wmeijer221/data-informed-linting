import logging
import os
from pathlib import Path
from typing import Any

from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.precomputed.read_writer import get_read_writer
from dille.data_loading.precomputed.util import to_non_none_composite_key
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import PropertyCalculator
from dille.util.serialization.object_proxy import to_proxy_if_proxiable

logger = logging.getLogger(__name__)


class PrecomputedCalculator(BasePandasReadCSVPropertyCalculator):
    """
    Loads properties from precoputed files, if they exist.
    You can specify a global file and local files, where we
    prioritize the content of the global files.
    """

    KEY = "precomputed"

    def __init__(self, config: DatasetApiConflictCheckerConfig):
        assert (
            "{file_name}" in config.local_precomputed_properties_file_name_format
        ), "precomputed_properties_file_format must contain '{file_name}'"
        super().__init__(config)
        self._loader = get_read_writer(config.precompute_loader_type)
        self._loaded_props = None

    def _pandas_read_csv(self, context: GuaranteeCalculationContext):
        filepath_or_buffer = context.kwargs.get_const(keyword="filepath_or_buffer")
        self._csv_filename = filepath_or_buffer
        self._try_load_from_global()
        if self._loaded_props is None:
            self._try_load_from_local()
        assert self._loaded_props is not None, "Did not load precomputed properties."

    def _calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        assert isinstance(self._loaded_props, dict), type(self._loaded_props)
        cache_key = self._build_cache_key(calculator, context)
        cache_key = to_non_none_composite_key(cache_key)
        prop = self._loaded_props[cache_key]
        proxied_prop = to_proxy_if_proxiable(prop)
        return proxied_prop

    def _try_load_from_global(self):
        prop_path = self._config.global_precomputed_input_file_path
        if prop_path is None:
            self._loaded_props: dict | None = None
            return
        if not os.path.exists(prop_path):
            return
        data = self._loader.read(prop_path)
        self._loaded_props = data[self._csv_filename]

    def _try_load_from_local(self):
        dataset_path_ = Path(self._csv_filename)
        precomputed_name = self._config.local_precomputed_properties_file_name_format.format(file_name=dataset_path_.name)
        local_prec_path = dataset_path_.with_name(precomputed_name)
        if not os.path.exists(local_prec_path):
            return
        data = self._loader.read(local_prec_path)
        self._loaded_props = data
