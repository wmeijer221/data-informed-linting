from typing import Any

import pandas

from dille.data_loading.rapid_csv import get_loader_from_key
from dille.util.astroid_utils import get_function_id_from_call
from dille.properties.property_helper import GuaranteeCalculator


def train_test_split_inherit_all_features(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    input_idx = context.output_idx // 2
    input = context.kwargs.get('arrays')
    input = input[input_idx]
    prop = context.property_helper.get_property_unsafe(
        input, context.property_name)
    return prop


def same_value_counts_as_input(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    input = context.kwargs.get('y')
    prop = context.property_helper.get_property_unsafe(
        input, "value_counts", column_name=context.target_column)
    return prop


def inherit_length(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    return None


def calculate_properties_with_shadow(context: GuaranteeCalculator.GuaranteeCalculationContext) -> Any:
    SHADOW_DS_KEY = '_dille_shadow_dataset'
    if hasattr(context.call_node, SHADOW_DS_KEY):
        shadow_dataset = getattr(context.call_node, SHADOW_DS_KEY)
    else:
        func_id = get_function_id_from_call(context.call_node)
        loader = get_loader_from_key(func_id)
        shadow_dataset: pandas.DataFrame = loader(context.call_node)
        setattr(context.call_node, SHADOW_DS_KEY, shadow_dataset)

    if context.target_column is None:
        match(context.property_name):
            case "shape":
                prop = shadow_dataset.shape
            case "columns":
                prop = shadow_dataset.columns
            case "dtypes":
                prop = shadow_dataset.dtypes
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")
    else:
        match(context.property_name):
            case "value_counts":
                prop = shadow_dataset[context.target_column].value_counts()
                return prop
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")

    return prop
