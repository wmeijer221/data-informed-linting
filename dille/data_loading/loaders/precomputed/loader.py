import logging
import os
from pathlib import Path
from typing import Any

from dille.astroid.kwargs import Kwargs
from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.loaders.precomputed.read_writer import get_read_writer
from dille.data_loading.loaders.precomputed.util import to_non_none_compound_key
from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import PropertyCalculator
from dille.util.dicts.compound_dictionary import CompoundDictionary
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
        super().__init__(config)
        self._loader = get_read_writer(config.precompute_loader_type)
        if "{file_name}" not in self._config.local_precomputed_properties_file_name_format:
            raise KeyError("precomputed_properties_file_format must contain '{file_name}'")

    def load_dataframe(self, context: GuaranteeCalculationContext, kwargs: Kwargs | None = None):
        self._try_load_from_global()
        if self._loaded_props is None:
            self._loaded_props = dict()
            self._try_load_from_local(context)

    def calculate(self, calculator: PropertyCalculator, context: GuaranteeCalculationContext) -> Any:
        if self._loaded_props is None:
            raise DilleException("`load_dataframe` must be called successfully before you call `calculate`")
        filepath = context.kwargs.get_const(key="filepath_or_buffer")
        if not isinstance(filepath, str):
            raise DilleException(f"Cannot load data when filepath_or_buffer is not string: {filepath}")
        comp_key = (
            context.property_name,
            context.target_column,
            # HACK: Somewhere this is turned into a string in the stored file;
            # this shouldn't be, but I can't be bothered to figure out why.
            str(context.output_idx),
        )
        comp_key = to_non_none_compound_key(comp_key)
        props = self._loaded_props[filepath]
        try:
            prop = props[comp_key]
        except KeyError:
            raise DilleException(f"Could not find precomputed properties for {filepath} {comp_key}")
        proxied_prop = to_proxy_if_proxiable(prop)
        return proxied_prop

    def _try_load_from_global(self):
        prop_path = self._config.global_precomputed_input_file_path
        if prop_path is None:
            self._loaded_props: dict | None = None
            return
        if not os.path.exists(prop_path):
            raise DilleException(f"Global precomputed properties file does not exist: {prop_path}")
        data = self._loader.read(prop_path)
        data = {key: CompoundDictionary(initial_dict=sub_dict) for key, sub_dict in data.items()}
        self._loaded_props = data

    def _try_load_from_local(self, context: GuaranteeCalculationContext):
        if self._loaded_props is None:
            raise DilleException("This should not happen.")
        filepath = context.kwargs.get_const(key="filepath_or_buffer")
        if filepath is None:
            raise DilleException("Could not load properties when `filepath_or_buffer` is None")
        if filepath not in self._loaded_props:
            dataset_path_ = Path(filepath)
            precomputed_name = self._config.local_precomputed_properties_file_name_format.format(file_name=dataset_path_.name)
            local_prec_path = dataset_path_.with_name(precomputed_name)
            if not os.path.exists(local_prec_path):
                raise DilleException(f"Local precomputed properties file does not exist: {local_prec_path}")
            data = self._loader.read(local_prec_path)
            data = CompoundDictionary(initial_dict=data)
            self._loaded_props[filepath] = data
        if filepath not in self._loaded_props:
            raise DilleException(f"Could not find precomputed properties for {filepath}")
