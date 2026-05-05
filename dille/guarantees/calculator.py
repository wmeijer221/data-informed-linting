from collections.abc import Sequence, Mapping, Callable
from dataclasses import dataclass
import logging
from typing import Optional, Any, TYPE_CHECKING

import astroid.nodes as nodes

from dille.definitions.prerequisites.evaluate import PrerequisiteEvaluator
from dille.guarantees.guarantee import Guarantee
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.enriched_kwargs import extract_call_arguments_from_call, EnrichedKwargs
from dille.util.dynamic_imports import import_object
from dille.exceptions.dille_exception import DilleException
from dille.base.config_loading import DatasetApiConflictCheckerConfig

if TYPE_CHECKING:
    # NOTE: Importing like this is necessary as we have a cyclic
    # dependency between `PropertyHelper` and `GuaranteeRequest`
    from dille.properties.property_helper import PropertyHelper

logger = logging.getLogger(__name__)


class GuaranteeCalculationException(DilleException):
    pass


@dataclass
class GuaranteeRequest:
    call_node: nodes.Call
    property_helper: "PropertyHelper"
    property_name: str
    output_idx: Optional[int]
    target_column: Optional[str]
    config: DatasetApiConflictCheckerConfig

    def __post_init__(self):
        if self.output_idx is not None and self.output_idx < 0:
            raise Exception(
                "output_idx should be -1 (to specify no use of index) or greater than that (to specify the use of index)."
            )

    def __str__(self):
        out = (
            f"{self.call_node} for property '{self.property_name}' "
            + f"(idx={self.output_idx}, col={self.target_column})"
        )
        return out


@dataclass
class GuaranteeCalculationContext(GuaranteeRequest):
    call_tracer: CallTracer
    data_tracer: DataTracer
    guarantee: Guarantee
    kwargs: EnrichedKwargs
    name_resolver: CallNameResolver


class GuaranteeCalculator:
    CalcMethod = Callable[[GuaranteeRequest], Any]

    def __init__(self, call_tracer: CallTracer, data_tracer: DataTracer, guarantees: Mapping[str, Sequence[Guarantee]]):
        self._call_tracer = call_tracer
        self._data_tracer = data_tracer
        self._guarantees = guarantees
        self._prerequisite_evaluator = PrerequisiteEvaluator(self._data_tracer, self._call_tracer)
        self._name_resolver = CallNameResolver(self._data_tracer, use_cache=True)

    def calculate(self, request: GuaranteeRequest) -> Any:
        # Find method guarantees
        func_id = self._name_resolver.resolve(request.call_node)
        if func_id not in self._guarantees:
            raise GuaranteeCalculationException(f"Could not find any guarantee definitions for '{func_id}'", request)
        guarantees = self._guarantees[func_id]

        # Find relevant guarantee
        keys = ["*", request.property_name]
        guarantees = [guarantee for guarantee in guarantees if any(key in guarantee.applies_to for key in keys)]
        guarantees = [
            guarantee
            for guarantee in guarantees
            if guarantee.applies_not_to is None or request.property_name not in guarantee.applies_not_to
        ]
        guarantees = [
            ele
            for ele in guarantees
            if self._prerequisite_evaluator.meets_parameter_set_to_requirement(ele, request.call_node)
        ]
        guarantees = [
            ele
            for ele in guarantees
            if self._prerequisite_evaluator.meets_constructor_set_to_requirement(ele, request.call_node)
        ]
        if len(guarantees) == 0:
            # i.e., this happens when guarantees generally exist for this API, but cannot be applied in the given context.
            raise GuaranteeCalculationException(f"Could not find any applicable guarantees for '{func_id}'", request)
        if len(guarantees) > 1:
            raise GuaranteeCalculationException(f"Found multiple guarantees for {request.property_name}", request)
        guarantee = guarantees[0]

        # Return from static variable.
        if guarantee.calculator is None:
            prop = guarantee.value
            return prop

        # Return from calculated variable
        calculate: GuaranteeCalculator.CalcMethod = import_object(guarantee.calculator)
        kwargs = extract_call_arguments_from_call(request.call_node, self._data_tracer)
        context = GuaranteeCalculationContext(
            call_node=request.call_node,
            property_helper=request.property_helper,
            property_name=request.property_name,
            output_idx=request.output_idx,
            target_column=request.target_column,
            config=request.config,
            call_tracer=self._call_tracer,
            data_tracer=self._data_tracer,
            guarantee=guarantee,
            kwargs=kwargs,
            name_resolver=self._name_resolver,
        )
        try:
            prop = calculate(context)
        except Exception as ex:
            raise GuaranteeCalculationException("Calculation raised an exception", guarantee, request, ex)
        return prop
