import logging
from typing import Any

import astroid.nodes as nodes

from dille.exceptions.dille_not_implemented import DilleNotImplementedError
from dille.guarantees.calculator import GuaranteeCalculationContext

logger = logging.getLogger(__name__)


def train_test_split_inherit_all_features(context: GuaranteeCalculationContext) -> Any:
    input_idx = context.output_idx // 2
    input = context.kwargs.get("arrays")
    input = input[input_idx]
    prop = context.property_resolver.get_properties(
        node=input, properties=context.property_name, column_name=context.target_column
    )
    return prop


def inherit_property(context: GuaranteeCalculationContext) -> Any:
    inherited_from = context.guarantee.get_variable("from_input")
    inherited_from = context.kwargs.get(inherited_from)
    if not isinstance(inherited_from, nodes.NodeNG):
        raise ValueError("inherited_form should be a NodeNG object")
    prop = context.property_resolver.get_properties(
        node=inherited_from, properties=context.property_name, column_name=context.target_column
    )
    return prop


def not_implemented_stub(context: GuaranteeCalculationContext) -> Any:
    raise DilleNotImplementedError("not_implemented_stub")
