from collections.abc import Callable, Generator, Sequence
import logging
from typing import Tuple, List, Any
import itertools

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

        self._guarantee_applyer = AstroidCommandHelper(
            subject=self, command_prefix="_apply_guarantees_to_")

    def apply_guarantees_on_operands_of(self, call_node: astroid.Call) -> bool:
        # raise NotImplementedError()
        return False

    def apply_guarantees_to_return_of(self, assign_node: astroid.Assign) -> bool:
        source = assign_node.value
        if not isinstance(source, astroid.Call):
            return False

        guarantees = self._calculate_guarantees_of(source)

        for (guarantee, calculated), target in itertools.product(guarantees, assign_node.targets):
            # Transforms all output to look like its an aggregate, so we can do uniform processing.
            if calculated.is_aggregate:
                agg_value = {
                    COMPOUND_PROPERTY_KEY_FORMAT.format(self._get_guarantee_name(guarantee), key):
                    value for key, value in calculated.value.items()
                }
            else:
                agg_value = {self._get_guarantee_name(
                    guarantee): calculated.value}

            # Assigns the property to the target.
            for key, value in agg_value.items():
                success, _ = self._guarantee_applyer.safe_call(
                    target,
                    key=key,
                    value=value
                )
                if not success:
                    logger.warning(
                        f"Unsupported assignment of guarantee to {type(target)} object. Skipping the other properties.")
                    break

        return True

    def _calculate_guarantees_of(self, call_node: astroid.Call) -> Generator[Tuple[Guarantee, CalculatedGuarantee]]:
        func_id = get_function_id_from_call(call_node)
        if func_id not in self._guarantees:
            logger.warning(
                f"Could not find guarantee for function id '{func_id}'")
            return False
        guarantees = self._guarantees[func_id]

        for guarantee in guarantees:
            result, success = self._calculate_guarantee_of(
                call_node, guarantee)
            if success:
                yield (guarantee, result)

    def _calculate_guarantee_of(
        self, call_node: astroid.Call, guarantee: Guarantee
    ) -> Tuple[CalculatedGuarantee, bool]:
        meets_prereq = meets_constructor_requirement(
            guarantee, call_node, self._call_tracer)
        if not meets_prereq:
            return None, False

        if guarantee.value is not None:
            return guarantee.value, True

        calculate: Callable = load_function_from_name(guarantee.calculator)
        context = GuaranteeContext(
            guarantee, call_node, self._data_tracer, self._call_tracer)

        try:
            result = calculate(context)
            assert isinstance(
                result, CalculatedGuarantee), f"Guarantee {type(result)} is not a CalculatedGuarantee"
        except Exception as e:
            logger.error(
                f"Could not calculate guarantee property {guarantee.calculator}: {e}")
            return None, False

        return (result, True)

    def _get_guarantee_name(self, guarantee: Guarantee) -> str:
        if guarantee.calculator is None:
            key = STATIC_PROPERTY_KEY_FORMAT.format(guarantee.name)
        else:
            key = CALCULATED_PROPERTY_KEY_FORMAT.format(
                guarantee.calculator, guarantee.name)
        return key

    def _apply_guarantees_to_name(self, target: astroid.Name, key: str, value: Any):
        data = self._data_tracer.get_properties(target, use_geq=True)
        data.properties.set(key, value)

    def _apply_guarantees_to_assignname(self, target: astroid.AssignName, key: str, value: Any):
        self._apply_guarantees_to_name(target, key, value)

    def _apply_guarantees_to_tuple(self, targets: astroid.Tuple, key: str, value: List[Any]):
        # TODO: We assume the target is a name, this cannot be true.
        assert all(isinstance(ele, (astroid.AssignName, astroid.Name)) for ele in target), \
            f"Assignment {target} is not assigning to a name, skipping"
        assert isinstance(value, Sequence), \
            "Trying to assign non-indexable object to a tuple"

        for idx, target in enumerate(targets.elts):
            data = self._data_tracer.get_properties(target, use_geq=True)
            val = value[idx]
            data.properties.set(key, val)

    def _apply_guarantees_to_subscript(self, target: astroid.Subscript, key: str, value: Any):
        assert isinstance(target.value, astroid.Name), f"Object {type(target.value)} is not a Name object."
        name = target.value.name


        # TODO: We're that the root of the target is a name object. This is probably unreasonable.
        pass
