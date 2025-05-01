import logging

import astroid

from dille.config import get_setting, ConfigKeys
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.loading import GuaranteeLoader
from dille.tracing.data_tracer import DataTracer
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.json_directory_reader import DirectoryReader

logger = logging.getLogger(__name__)



class GuaranteeEvaluator:
    def __init__(self, reader: DirectoryReader, data_tracer: DataTracer):
        loader = GuaranteeLoader(reader)
        self._guarantees = loader.load_per_api_endpoint()
        self._data_tracer = data_tracer

    def apply_post_guarantees_on_operands_of(self, call_node: astroid.Call) -> bool:
        func_id = get_function_id_from_call(call_node)
        if func_id not in self._guarantees:
            logger.warning(f"Could not find guarantee for function id '{func_id}'")
            return False
        guarantees = self._guarantees[func_id]

        for guarantee in guarantees:
            self._apply_post_guarantee_on_operands_of(call_node, guarantee)

        return True
        
    
    def _apply_post_guarantee_on_operands_of(self, call_node: astroid.Call, guarantee: Guarantee):
        pass