import logging
from dataclasses import dataclass
from typing import Any

import astroid.nodes as nodes

from dille.astroid_tools.astroid_exception import DilleAstroidNodeException
from dille.base.checker_state import CheckerState
from dille.exceptions.decorator import raise_as
from dille.exceptions.safe import safe
from dille.guarantees.guarantee import Guarantee
from dille.tracing.column_attributes import is_column_attribute
from dille.util.check_type import check_type
from dille.util.invocation_counter import GUARANTEE_INVOCATION

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, frozen=True)
class GuaranteeRequest:
    """A request for a property on a particular dataset or dataframe column."""

    state: CheckerState
    # A column that is read as an attribute (e.g., `df.a`) stands for its subscript (`df["a"]`).
    node: nodes.Call | nodes.Subscript | nodes.Attribute
    property_name: str
    output_idx: int | None
    target_column: str | None

    def __post_init__(self):
        if self.output_idx is not None and self.output_idx < -1:
            raise ValueError("output_idx must be -1 or greater")

    def __str__(self):
        return f"{self.node} for property '{self.property_name}' " f"(idx={self.output_idx}, col={self.target_column})"


class GuaranteeCalculatorError(DilleAstroidNodeException):
    """
    Raised when a guarantee calculation request raised an exception.
    """

    def __init__(self, calculator: "GuaranteeCalculator", request: GuaranteeRequest):
        request_kwargs = {key: value for key, value in request.__dict__.items() if not key.startswith("_")}
        super().__init__(calculator, request, **request_kwargs)


@dataclass(kw_only=True, frozen=True)
class GuaranteeCalculationContext(GuaranteeRequest):
    """The request enriched with the objects needed to evaluate a guarantee."""

    guarantee: Guarantee


class GuaranteeCalculator:
    def __init__(self, state: CheckerState):
        self._state = state

    @raise_as(GuaranteeCalculatorError)
    def calculate(self, request: GuaranteeRequest) -> Any:
        if isinstance(request.node, nodes.Call):
            api_endpoint = self._state.call_name_resolver.resolve(request.node)
            api_endpoint = check_type(api_endpoint, str)
        elif isinstance(request.node, nodes.Subscript):
            api_endpoint = "dille.guarantees.subscript"
        elif is_column_attribute(request.node, self._state):
            # pandas reads a column as an attribute (e.g., `df.a`) as its subscript (`df["a"]`).
            api_endpoint = "dille.guarantees.subscript"
        else:
            raise TypeError(f"Unsupported guarantee request node: {type(request.node).__name__}")

        candidates = self._find_guarantees(api_endpoint, request.property_name)
        eligible = list()
        for guarantee in candidates:
            context = self._build_context(guarantee, request)
            if _precondition_is_true(guarantee, context):
                eligible.append((guarantee, context))

        if len(eligible) != 1:
            candidate_ids = ", ".join(guarantee.id for guarantee, _ in eligible) or "none"
            raise ValueError(
                f"Expected exactly one guarantee for '{api_endpoint}' and property '{request.property_name}', "
                f"found {len(eligible)} (candidates: {candidate_ids})"
            )

        guarantee, context = eligible[0]
        result = self._calculate_and_count(guarantee, context)
        return result

    def _find_guarantees(self, api_endpoint: str, property_name: str) -> list[Guarantee]:
        return [
            guarantee
            for guarantee in self._state.guarantee_registry.for_endpoint(api_endpoint)
            if ("*" in guarantee.applies_to or property_name in guarantee.applies_to)
            and (guarantee.applies_not_to is None or property_name not in guarantee.applies_not_to)
        ]

    def _build_context(self, guarantee: Guarantee, request: GuaranteeRequest) -> GuaranteeCalculationContext:
        return GuaranteeCalculationContext(
            state=self._state,
            node=request.node,
            property_name=request.property_name,
            output_idx=request.output_idx,
            target_column=request.target_column,
            guarantee=guarantee,
        )

    def _calculate_and_count(self, guarantee: Guarantee, context: GuaranteeCalculationContext) -> Any:
        invocation_counter = self._state.invocation_counter
        try:
            result = guarantee.calculator(context)
        except Exception:
            invocation_counter.count(GUARANTEE_INVOCATION, guarantee.id, failed_with_error=True)
            raise
        invocation_counter.count(GUARANTEE_INVOCATION, guarantee.id, failed_with_error=False)
        return result


@safe
def _precondition_is_true(guarantee: Guarantee, context: GuaranteeCalculationContext) -> bool:
    if guarantee.precondition is None:
        return True
    is_true = guarantee.precondition(context)
    return is_true
