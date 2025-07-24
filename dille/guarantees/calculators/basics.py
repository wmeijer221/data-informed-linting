from typing import Any
import logging

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.util.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.util.astroid.stringify import stringify

logger = logging.getLogger(__name__)


def train_test_split_inherit_all_features(context: GuaranteeCalculationContext) -> Any:
    input_idx = context.output_idx // 2
    input = context.kwargs.get("arrays")
    input = input[input_idx]
    prop = context.property_helper.get_property_unsafe(
        input, context.property_name, context.target_column)
    return prop


def inherit_property(context: GuaranteeCalculationContext) -> Any:
    inherited_from = context.guarantee.get_variable("from_input")
    inherited_from = context.kwargs.get(inherited_from)
    prop = context.property_helper.get_property_unsafe(
        inherited_from, context.property_name, column_name=context.target_column
    )
    return prop


def not_implemented_stub(context: GuaranteeCalculationContext) -> Any:
    msg = f'Guarantee calculation for {stringify(context.call_node)} ' \
          + f'for property "{context.property_name}" ' \
          + f'(col="{context.target_column}")'
    raise DilleNotImplementedError(msg, context)
