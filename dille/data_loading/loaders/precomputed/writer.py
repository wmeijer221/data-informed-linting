import logging
import os
from pathlib import Path

import astroid.nodes as nodes

from dille.astroid.enriched_kwargs import build_enriched_kwargs_from_call
from dille.data_loading.loaders.precomputed.read_writer import get_read_writer
from dille.data_loading.loaders.precomputed.util import to_non_none_compound_key
from dille.tracing.data_tracer import DataTrace, DataTracer
from dille.util.dicts.compound_dictionary import CompoundDictionary
from dille.util.serialization.object_proxy import ObjectProxy

logger = logging.getLogger(__name__)


class PrecomputeWriter:
    def __init__(
        self,
        file_type: str,
        data_tracer: DataTracer,
        global_precompute_path: Path | None,
        precomputed_properties_file_format: str,
    ):
        self._writer = get_read_writer(file_type)
        self._data_tracer = data_tracer
        self._global_precompute_path = global_precompute_path
        self._precomputed_properties_file_format = precomputed_properties_file_format
        # NOTE: Yes, this must be a non-f-string. We're checking whether the string contains the template.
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
                    or not isinstance(trace._node.parent.value, nodes.Call)
                    or not hasattr(trace._node.parent.value.func, "attrname")
                    or trace._node.parent.value.func.attrname != "read_csv"
                ):
                    continue
                # Now we're extracting the properties.
                kwargs = build_enriched_kwargs_from_call(trace._node.parent.value, self._data_tracer, set_defaults=True)
                filepath = kwargs.get_const(keyword="filepath_or_buffer")
                props = CompoundDictionary()
                for comp_key, value in trace._properties.items():
                    target_column, output_idx, propery_name = comp_key
                    # NOTE: We're swapping the order of the index here;
                    # make sure this stays consistent with the `PrecomputeReader`.
                    comp_key = (propery_name, target_column, output_idx)
                    comp_key = to_non_none_compound_key(comp_key)
                    value = value if not isinstance(value, ObjectProxy) else value.to_dict()
                    props[comp_key] = value
                props = props.to_dict()
                precomp_props[filepath] = props
        return precomp_props

    def _write_to_global(self, precomputed: dict):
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
