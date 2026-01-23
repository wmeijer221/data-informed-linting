from functools import partial
import json
import logging
import os
from pathlib import Path

import astroid
import pandas as pd

from dille.astroid.enriched_kwargs import extract_call_arguments_from_call
from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.tracing.data_tracer import DataTracer, DataTrace
from dille.util.compound_dictionary import CompoundDictionary
from dille.util.serialization.pandas_and_numpy_type_encoder import PandasAndNumpyTypeEncoder
from dille.util.serialization.object_proxy import ObjectProxy, to_proxy_if_proxiable


logger = logging.getLogger(__name__)


class PrecomputedLoader:
    """
    Loads properties from precoputed files, if they exist.
    You can specify a global file and local files, where we
    prioritize the content of the global files.
    """

    def __init__(self, precomputed_properties_path: Path, precomputed_properties_file_format: str):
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
        comp_key = _to_non_none_compound_key(comp_key)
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
            raise DilleException(
                f"Global precomputed properties file does not exist: {self._precomputed_properties_path}"
            )
        with open(self._precomputed_properties_path, "r") as global_prec_file:
            data = json.loads(global_prec_file.read())
        data = {key: CompoundDictionary(initial_dict=sub_dict) for key, sub_dict in data.items()}
        self._loaded_props = data

    def _try_load_from_local(self, dataset_path: str):
        dataset_path_ = Path(dataset_path)
        precomputed_name = self._precomputed_properties_file_format.format(file_name=dataset_path_.name)
        local_prec_path = dataset_path_.with_name(precomputed_name)
        if not os.path.exists(local_prec_path):
            raise DilleException(f"Local precomputed properties file does not exist: {local_prec_path}")
        with open(local_prec_path, "r") as local_prec_file:
            data = json.loads(local_prec_file.read())
        data = CompoundDictionary(initial_dict=data)
        self._loaded_props[dataset_path] = data


class PrecomputeWriter:
    def __init__(self, data_tracer: DataTracer, global_precompute_path: Path, precomputed_properties_file_format: str):
        self._data_tracer = data_tracer
        self._global_precompute_path = global_precompute_path
        self._precomputed_properties_file_format = precomputed_properties_file_format
        if "{file_name}" not in self._precomputed_properties_file_format:
            raise KeyError("precomputed_properties_file_format must contain '{file_name}'")

    def write(self):
        precomputed = self._collect_precomputed()
        if self._global_precompute_path is not None:
            self._write_to_global(precomputed)
        else:
            self._write_to_local(precomputed)

    def _collect_precomputed(self):
        # HACK: We're using a lot of private attributes in this method; it's for good cause, I swear!
        precomp_props = dict()
        data = self._data_tracer._data
        for data_trace in data.values():
            traces: dict[int, DataTrace] = data_trace._trace
            for trace in traces.values():
                # It needs to be an assignment, where the assigned value comes
                # from a method, and that method is read_csv.
                if (
                    not hasattr(trace._node.parent, "value")
                    or not isinstance(trace._node.parent.value, astroid.nodes.Call)
                    or not hasattr(trace._node.parent.value.func, "attrname")
                    or trace._node.parent.value.func.attrname != "read_csv"
                ):
                    continue
                # Now we're extracting the properties.
                kwargs = extract_call_arguments_from_call(
                    trace._node.parent.value, self._data_tracer, set_defaults=True
                )
                filepath = kwargs.get_const(key="filepath_or_buffer")
                props = CompoundDictionary()
                for comp_key, value in trace._properties.items():
                    target_column, output_idx, propery_name = comp_key
                    # NOTE: We're swapping the order of the index here;
                    # make sure this stays consistent with the `PrecomputeReader`.
                    comp_key = (propery_name, target_column, output_idx)
                    comp_key = _to_non_none_compound_key(comp_key)
                    value = value if not isinstance(value, ObjectProxy) else value.to_dict()
                    props[comp_key] = value
                props = props.to_dict()
                precomp_props[filepath] = props
        return precomp_props

    def _write_to_global(self, precomputed: dict):
        logger.info(f"Writing global precomputed properties to {self._global_precompute_path}")
        os.makedirs(self._global_precompute_path.parent, exist_ok=True)
        with open(self._global_precompute_path, "w+") as global_precompute_file:
            j_data = json.dumps(precomputed, cls=PandasAndNumpyTypeEncoder)
            global_precompute_file.write(j_data)

    def _write_to_local(self, precomputed: dict):
        for dataset_file_name, data in precomputed.items():
            dataset_file_name = Path(dataset_file_name)
            prec_file_name = self._precomputed_properties_file_format.format(file_name=dataset_file_name.name)
            prec_file_name = dataset_file_name.parent.joinpath(prec_file_name)
            logger.info(f"Writing local precomputed properties to {prec_file_name}")
            with open(prec_file_name, "w+") as prec_file:
                j_data = json.dumps(data, cls=PandasAndNumpyTypeEncoder)
                prec_file.write(j_data)


def _to_non_none_compound_key(comp_key: tuple) -> tuple:
    # We replace `None` entries as they're automatically parsed by
    # json when they're used as keys. Parsing it ourselves gives us
    # control over the matter.
    new_key = tuple(ele if ele is not None else "None" for ele in comp_key)
    return new_key
