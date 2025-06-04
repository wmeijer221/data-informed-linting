from typing import Any

from dille.guarantees.calculator import GuaranteeCalculationContext


def train_test_split_inherit_all_features(context: GuaranteeCalculationContext) -> Any:
    input_idx = context.output_idx // 2
    input = context.kwargs.get("arrays")
    input = input[input_idx]
    prop = context.property_helper.get_property_unsafe(
        input, context.property_name, context.target_column)
    return prop


def inherit_property(context: GuaranteeCalculationContext) -> Any:
    inherited_from = context.guarantee.variables["from_input"]
    inherited_from = context.kwargs.get(inherited_from)
    prop = context.property_helper.get_property_unsafe(
        inherited_from, context.property_name, column_name=context.target_column
    )
    return prop
