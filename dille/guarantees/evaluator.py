from collections.abc import Callable, Generator
import logging
from typing import Any, Tuple

import astroid

from dille.definitions.prerequisites.evaluate import meets_constructor_requirement
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_context import GuaranteeContext
from dille.guarantees.loading import GuaranteeLoader
from dille.tracing.data_tracing.data_tracer import DataTracer
from dille.tracing.call_tracing.object_call_tracer import ObjectCallTracer
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.dynamic_imports import load_function_from_name
from dille.util.json_directory_reader import DirectoryReader

# TODO: This key fully ignores the formatting used in the property while it shouldn't.
CALCULATED_PROPERTY_KEY_FORMAT = "guarantee;{}:{}"
STATIC_PROPERTY_KEY_FORMAT = "guarantee;{}"

logger = logging.getLogger(__name__)


class GuaranteeEvaluator:
    def __init__(self, reader: DirectoryReader, data_tracer: DataTracer, call_tracer: ObjectCallTracer):
        loader = GuaranteeLoader(reader)
        self._guarantees = loader.load_per_api_endpoint()
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer

    def apply_guarantees_on_operands_of(self, call_node: astroid.Call) -> bool:
        # raise NotImplementedError()
        return False

    def apply_guarantees_to_return_of(self, assign_node: astroid.Assign) -> bool:
        source = assign_node.value
        if not isinstance(source, astroid.Call):
            return False
        # TODO: We assume there is only one return value, which cannot be true.
        if len(assign_node.targets) > 1:
            logger.warning(f"Assignment {assign_node} has multiple return values, skipping...")
            return
        target = assign_node.targets[0]
        # TODO: We assume the target is a name, this cannot be true.
        if not isinstance(target, (astroid.AssignName, astroid.Name)):
            logger.warning(f"Assignment {assign_node} is not assigning to a name, skipping")
            return

        self._set_guarantees(source, target)

        return True

    def _calculate_guarantees_of(self, call_node: astroid.Call) -> Generator[Tuple[Guarantee, Any]]:
        func_id = get_function_id_from_call(call_node)
        if func_id not in self._guarantees:
            logger.warning(f"Could not find guarantee for function id '{func_id}'")
            return False
        guarantees = self._guarantees[func_id]

        for guarantee in guarantees:
            result, success = self._calculate_guarantee_of(call_node, guarantee)
            if success:
                yield (guarantee, result)

    def _calculate_guarantee_of(self, call_node: astroid.Call, guarantee: Guarantee) -> Tuple[Any, bool]:
        meets_prereq = meets_constructor_requirement(guarantee, call_node, self._call_tracer)
        if not meets_prereq:
            return None, False

        if guarantee.value is not None:
            return guarantee.value, True

        calculate: Callable = load_function_from_name(guarantee.calculator)
        context = GuaranteeContext(guarantee, call_node, self._data_tracer, self._call_tracer)

        try:
            value = calculate(context)
        except Exception as e:
            logger.error(f"Could not calculate guarantee property {guarantee.calculator}: {e}")
            return None, False

        return value, True

    def _set_guarantees(self, source: astroid.Call, target: astroid.Name):
        data = self._data_tracer.get_properties(target, use_geq=True)
        guarantees = self._calculate_guarantees_of(source)
        # TODO: Add support to set multiple guarantees using the same method.
        # This will prevent A LOT of duplicate code in the calculator methods.
        for guarantee, value in guarantees:
            if guarantee.calculator is None:
                key = STATIC_PROPERTY_KEY_FORMAT.format(guarantee.name)
            else:
                key = CALCULATED_PROPERTY_KEY_FORMAT.format(guarantee.calculator, guarantee.name)
            data.properties.set(key, value)
