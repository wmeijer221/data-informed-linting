from collections.abc import Sequence, Mapping, Callable
from dataclasses import dataclass
import logging
from typing import Optional, Any, TYPE_CHECKING

import astroid

from dille.definitions.prerequisites.evaluate import (
    meets_constructor_set_to_requirement,
    meets_parameter_set_to_requirement,
)
from dille.guarantees.guarantee import Guarantee
from dille.tracing.call_tracer import CallTracer
from dille.util.dynamic_imports import import_object
from dille.util.astroid.call_interface import extract_call_arguments_from_node, get_function_id_from_call, Kwargs
from dille.util.astroid.stringify import stringify

if TYPE_CHECKING:
    # NOTE: Importing like this is necessary as we have a cyclic
    # dependency between `PropertyHelper` and `GuaranteeRequest`
    from dille.properties.property_helper import PropertyHelper

logger = logging.getLogger(__name__)


class GuaranteeCalculationException(Exception):
    _PREFIX = "Could not calculate guarantee:"

    def __init__(self, *args):
        super().__init__(GuaranteeCalculationException._PREFIX, *args)


@dataclass
class GuaranteeRequest:
    call_node: astroid.Call
    property_helper: "PropertyHelper"
    property_name: str
    output_idx: Optional[int]
    target_column: Optional[str]

    def __str__(self):
        out = (
            f"{stringify(self.call_node)} for property '{self.property_name}' "
            + f"(idx={self.output_idx}, col={self.target_column})"
        )
        return out


@dataclass
class GuaranteeCalculationContext(GuaranteeRequest):
    call_tracer: CallTracer
    guarantee: Guarantee
    kwargs: Kwargs


class GuaranteeCalculator:
    CalcMethod = Callable[[GuaranteeRequest], Any]

    def __init__(self, call_tracer: CallTracer, guarantees: Mapping[str, Sequence[Guarantee]]):
        self._call_tracer = call_tracer
        self._guarantees = guarantees

    def calculate(self, request: GuaranteeRequest) -> Any:
        # Find method guarantees
        func_id = get_function_id_from_call(request.call_node)
        if func_id not in self._guarantees:
            raise GuaranteeCalculationException(
                f'Function "{func_id}" has no guarantees to resolve {request}', func_id, request)
        guarantees = self._guarantees[func_id]

        # Find relevant guarantee
        keys = ["*", request.property_name]
        guarantees = [guarantee for guarantee in guarantees if any(
            key in guarantee.applies_to for key in keys)]
        guarantees = [
            guarantee
            for guarantee in guarantees
            if guarantee.applies_not_to is None or request.property_name not in guarantee.applies_not_to
        ]
        guarantees = [ele for ele in guarantees if meets_parameter_set_to_requirement(
            ele, request.call_node)]
        guarantees = [
            ele for ele in guarantees if meets_constructor_set_to_requirement(ele, request.call_node, self._call_tracer)
        ]
        if len(guarantees) == 0:
            raise GuaranteeCalculationException(f"Could not find guarantee for function '{func_id}' " +
                                                f"addressing property '{request.property_name}'", func_id, request.property_name)
        if len(guarantees) > 1:
            raise GuaranteeCalculationException(
                f"Function '{func_id}' has multiple guarantees " +
                f"addressing property '{request.property_name}'", func_id, request.property_name
            )
        guarantee = guarantees[0]

        # Return from static variable.
        if guarantee.calculator is None:
            prop = guarantee.value
            return prop

        # Return from calculated variable
        calculate: GuaranteeCalculator.CalcMethod = import_object(
            guarantee.calculator)
        kwargs = extract_call_arguments_from_node(request.call_node)
        context = GuaranteeCalculationContext(
            request.call_node,
            request.property_helper,
            request.property_name,
            request.output_idx,
            request.target_column,
            self._call_tracer,
            guarantee,
            kwargs,
        )
        try:
            prop = calculate(context)
        except Exception as ex:
            raise GuaranteeCalculationException(
                f"'Calculating {guarantee}' for {request} raised an exception: {ex}",
                guarantee, request, ex)
        return prop
