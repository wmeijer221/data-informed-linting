from collections.abc import Callable, Generator
import logging
from typing import Tuple, List

import astroid

from dille.definitions.prerequisites.evaluate import meets_constructor_requirement
from dille.guarantees.calculated_guarantee import CalculatedGuarantee
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.guarantee_context import GuaranteeContext
from dille.guarantees.loading import GuaranteeLoader
from dille.tracing.data_tracing.data_tracer import DataTracer
from dille.tracing.call_tracing.object_call_tracer import ObjectCallTracer
from dille.util.astroid_utils import get_function_id_from_call
from dille.util.dynamic_imports import load_function_from_name
from dille.util.json_directory_reader import DirectoryReader
from dille.util.command_helper.astroid_command_helper import AstroidCommandHelper

# TODO: This key fully ignores the formatting used in the property while it shouldn't.
CALCULATED_PROPERTY_KEY_FORMAT = "guarantee;{}:{}"
COMPOUND_PROPERTY_KEY_FORMAT = "guarantee;{};{}"
STATIC_PROPERTY_KEY_FORMAT = "guarantee;{}"


logger = logging.getLogger(__name__)


class GuaranteeEvaluator:
    def __init__(self, reader: DirectoryReader, data_tracer: DataTracer, call_tracer: ObjectCallTracer):
        loader = GuaranteeLoader(reader)
        self._guarantees = loader.load_per_api_endpoint()
        self._data_tracer = data_tracer
        self._call_tracer = call_tracer

        self._guarantee_applyer = AstroidCommandHelper(subject=self, command_prefix="_apply_guarantees_to_")

    def apply_guarantees_on_operands_of(self, call_node: astroid.Call) -> bool:
        # raise NotImplementedError()
        return False

    def apply_guarantees_to_return_of(self, assign_node: astroid.Assign) -> bool:
        source = assign_node.value
        if not isinstance(source, astroid.Call):
            return False

        guarantees = list(self._calculate_guarantees_of(source))

        for target in assign_node.targets:
            success, _ = self._guarantee_applyer.safe_call(target, guarantees=guarantees)
            if not success:
                logger.warning(f"Unsupported assignment of guarantee to {type(target)} object")

        return True

    def _calculate_guarantees_of(self, call_node: astroid.Call) -> Generator[Tuple[Guarantee, CalculatedGuarantee]]:
        func_id = get_function_id_from_call(call_node)
        if func_id not in self._guarantees:
            logger.warning(f"Could not find guarantee for function id '{func_id}'")
            return False
        guarantees = self._guarantees[func_id]

        for guarantee in guarantees:
            result, success = self._calculate_guarantee_of(call_node, guarantee)
            if success:
                yield (guarantee, result)

    def _calculate_guarantee_of(
        self, call_node: astroid.Call, guarantee: Guarantee
    ) -> Tuple[CalculatedGuarantee, bool]:
        meets_prereq = meets_constructor_requirement(guarantee, call_node, self._call_tracer)
        if not meets_prereq:
            return None, False

        if guarantee.value is not None:
            return guarantee.value, True

        calculate: Callable = load_function_from_name(guarantee.calculator)
        context = GuaranteeContext(guarantee, call_node, self._data_tracer, self._call_tracer)

        try:
            result = calculate(context)
            assert isinstance(result, CalculatedGuarantee), f"Guarantee {type(result)} is not a CalculatedGuarantee"
        except Exception as e:
            logger.error(f"Could not calculate guarantee property {guarantee.calculator}: {e}")
            return None, False

        return (result, True)

    def _get_guarantee_name(self, guarantee: Guarantee) -> str:
        if guarantee.calculator is None:
            key = STATIC_PROPERTY_KEY_FORMAT.format(guarantee.name)
        else:
            key = CALCULATED_PROPERTY_KEY_FORMAT.format(guarantee.calculator, guarantee.name)
        return key

    def _apply_guarantees_to_name(self, target: astroid.Name, guarantees: List[CalculatedGuarantee]):
        data = self._data_tracer.get_properties(target, use_geq=True)
        # TODO: Add support to set multiple guarantees using the same method.
        # This will prevent A LOT of duplicate code in the calculator methods.
        for guarantee, value in guarantees:
            value = value.value if value.is_aggregate else {self._get_guarantee_name(guarantee): value.value}
            for key, val in value.items():
                key_prefix = self._get_guarantee_name(guarantee)
                key = COMPOUND_PROPERTY_KEY_FORMAT.format(key_prefix, key)
                data.properties.set(key, val)

    def _apply_guarantees_to_assignname(self, target: astroid.AssignName, guarantees: List[CalculatedGuarantee]):
        res = self._apply_guarantees_to_name(target, guarantees=guarantees)
        return res

    def _apply_guarantees_to_tuple(self, target: astroid.Tuple, guarantees: List[CalculatedGuarantee]):
        targets = list(target.elts)
        # TODO: We assume the target is a name, this cannot be true.
        assert all(
            isinstance(ele, (astroid.AssignName, astroid.Name)) for ele in target
        ), f"Assignment {target} is not assigning to a name, skipping"
        for idx, target in enumerate(targets):
            data = self._data_tracer.get_properties(target, use_geq=True)
            # TODO: Add support to set multiple guarantees using the same method.
            # This will prevent A LOT of duplicate code in the calculator methods.
            for guarantee, value in guarantees:
                assert value.is_tuple, f"Guarantee {type(value)} is not a tuple of guarantees"

                value = value[idx] if value.is_aggregate else {self._get_guarantee_name(guarantee): value[idx]}

                for key, val in value.items():
                    key_prefix = self._get_guarantee_name(guarantee)
                    key = COMPOUND_PROPERTY_KEY_FORMAT.format(key_prefix, key)
                    data.properties.set(key, val)

    def _apply_guarantees_to_subscript(self, target: astroid.Subscript, guarantees: List[CalculatedGuarantee]):
        #
        pass
