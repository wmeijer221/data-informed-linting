from functools import partial
import logging
import os
from pathlib import Path

import pandas as pd

from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.util.compound_dictionary import CompoundDictionary
from dille.util.serialization.object_proxy import to_proxy_if_proxiable
from dille.data_loading.loaders.precomputed.util import to_non_none_compound_key
from dille.data_loading.loaders.precomputed.read_writer import get_read_writer

logger = logging.getLogger(__name__)


class PrecomputedLoader:
    """
    Loads properties from precoputed files, if they exist.
    You can specify a global file and local files, where we
    prioritize the content of the global files.
    """

    def __init__(self, file_type: str, precomputed_properties_path: Path, precomputed_properties_file_format: str):
        self._loader = get_read_writer(file_type)
        self._precomputed_properties_path = precomputed_properties_path
        self._precomputed_properties_file_format = precomputed_properties_file_format
        if "{file_name}" not in self._precomputed_properties_file_format:
            raise KeyError("precomputed_properties_file_format must contain '{file_name}'")
        self._try_load_from_global()
        if self._loaded_props is None:
            self._loaded_props = dict()

    def load_dataset_properties(self, context: GuaranteeCalculationContext) -> pd.DataFrame:
        filepath = context.kwargs.get_const(key="filepath_or_buffer")

        if filepath not in self._loaded_props:
            self._try_load_from_local(filepath)

        if filepath not in self._loaded_props:
            raise DilleException(f"Could not find precomputed properties for {filepath}")

        resolver = partial(self._get_property, filepath=filepath)
        return resolver

    def _get_property(self, filepath: str, context: GuaranteeCalculationContext):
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
        if self._precomputed_properties_path is None:
            self._loaded_props = None
            return
        if not os.path.exists(self._precomputed_properties_path):
            raise DilleException(f"Global precomputed properties file does not exist: {self._precomputed_properties_path}")
        data = self._loader.read(self._precomputed_properties_path)
        data = {key: CompoundDictionary(initial_dict=sub_dict) for key, sub_dict in data.items()}
        self._loaded_props = data

    def _try_load_from_local(self, dataset_path: str):
        dataset_path_ = Path(dataset_path)
        precomputed_name = self._precomputed_properties_file_format.format(file_name=dataset_path_.name)
        local_prec_path = dataset_path_.with_name(precomputed_name)
        if not os.path.exists(local_prec_path):
            raise DilleException(f"Local precomputed properties file does not exist: {local_prec_path}")
        data = self._loader.read(local_prec_path)
        data = CompoundDictionary(initial_dict=data)
        self._loaded_props[dataset_path] = data
