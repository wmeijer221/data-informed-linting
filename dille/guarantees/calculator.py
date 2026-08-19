import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import astroid.nodes as nodes

from dille.astroid.call_name_resolver import CallNameResolver
from dille.astroid.kwargs.enriched_kwargs import (
    EnrichedKwargs,
    build_enriched_kwargs_from_call,
    build_enriched_kwargs_from_subscript,
)
from dille.base.config_loading import DatasetApiConflictCheckerConfig
from dille.definitions.prerequisites.evaluate import PrerequisiteEvaluator
from dille.guarantees.guarantee import Guarantee
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.util.importing.dynamic_imports import import_method

if TYPE_CHECKING:
    # NOTE: Importing like this is necessary as we have a cyclic
    # dependency between `PropertyResolver` and `GuaranteeRequest`
    from dille.tracing.property_resolver import PropertyResolver

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, frozen=True)
class GuaranteeRequest:
    """
    Data object representing a single request for a property
    on a particular data frame column.
    """

    node: nodes.Call | nodes.Subscript
    property_resolver: "PropertyResolver"
    property_name: str
    output_idx: int | None
    target_column: str | None
    config: DatasetApiConflictCheckerConfig

    def __post_init__(self):
        if self.output_idx is not None and self.output_idx < 0:
            raise Exception(
                "output_idx should be -1 (to specify no use of index) or greater than that (to specify the use of index)."
            )

    def __str__(self):
        out = f"{self.node} for property '{self.property_name}' " + f"(idx={self.output_idx}, col={self.target_column})"
        return out


@dataclass(kw_only=True, frozen=True)
class GuaranteeCalculationContext(GuaranteeRequest):
    """
    Enriched version of `GuaranteeRequest` that adds all
    objects necessary to calculate something.
    """

    call_tracer: CallTracer
    data_tracer: DataTracer
    guarantee: Guarantee
    kwargs: EnrichedKwargs
    name_resolver: CallNameResolver


class GuaranteeCalculator:
    CalcMethod: TypeAlias = Callable[[GuaranteeRequest], Any]

    def __init__(self, call_tracer: CallTracer, data_tracer: DataTracer, guarantees: Mapping[str, Sequence[Guarantee]]):
        self._call_tracer = call_tracer
        self._data_tracer = data_tracer
        self._guarantees = guarantees
        self._prerequisite_evaluator = PrerequisiteEvaluator(self._data_tracer, self._call_tracer)
        self._name_resolver = CallNameResolver(self._data_tracer)

    def calculate(self, request: GuaranteeRequest) -> Any:
        if isinstance(request.node, nodes.Call):
            prop = self.__calculate_with_call(request)
        else:
            prop = self.__calculate_with_subscript(request)
        return prop

    def __calculate_with_call(self, request: GuaranteeRequest) -> Any:
        assert isinstance(request.node, nodes.Call), type(request.node)
        # Find method's guarantees
        func_id = self._name_resolver.resolve(request.node)
        assert isinstance(func_id, str), type(func_id)
        guarantees = self.__find_guarantees(func_id, request.property_name)
        # Filters guarantees based on prerequisites.
        guarantees = [
            ele
            for ele in guarantees
            if self._prerequisite_evaluator.meets_parameter_set_to_requirement(ele, request.node)
            and self._prerequisite_evaluator.meets_constructor_set_to_requirement(ele, request.node)
        ]
        # There should be exactly one guarantee that addresses the property
        # under the given parameter/constructor requirements.
        assert len(guarantees) == 1, (func_id, request.property_name, len(guarantees))
        guarantee = guarantees[0]
        kwargs = build_enriched_kwargs_from_call(request.node, self._data_tracer)
        prop = self.__calculate_guarantee(guarantee, request, kwargs)
        return prop

    def __calculate_with_subscript(self, request: GuaranteeRequest) -> Any:
        assert isinstance(request.node, nodes.Subscript), type(request.node)
        subscript_guarantee_key = "dille.guantees.subscript"
        guarantees = self.__find_guarantees(subscript_guarantee_key, request.property_name)
        # There should be exactly one guarantee that addresses the property
        # under the given parameter/constructor requirements.
        assert len(guarantees) == 1, (subscript_guarantee_key, request.property_name, len(guarantees))
        guarantee = guarantees[0]
        kwargs = build_enriched_kwargs_from_subscript(request.node, self._data_tracer)
        prop = self.__calculate_guarantee(guarantee, request, kwargs)
        return prop

    def __find_guarantees(self, func_id: str, property_name: str) -> list[Guarantee]:
        assert func_id in self._guarantees, func_id
        guarantees = self._guarantees[func_id]
        # Find relevant guarantee
        keys = ["*", property_name]
        guarantees = [guarantee for guarantee in guarantees if any(key in guarantee.applies_to for key in keys)]
        guarantees = [
            guarantee
            for guarantee in guarantees
            if guarantee.applies_not_to is None or property_name not in guarantee.applies_not_to
        ]
        return guarantees

    def __calculate_guarantee(self, guarantee: Guarantee, request: GuaranteeRequest, kwargs: EnrichedKwargs) -> Any:
        # Return property when it is defined as a constant.
        if guarantee.calculator is None:
            prop = guarantee.value
            return prop

        # Return calculated variable
        calculate = import_method(guarantee.calculator)
        context = GuaranteeCalculationContext(
            node=request.node,
            property_resolver=request.property_resolver,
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
        prop = calculate(context)
        return prop
