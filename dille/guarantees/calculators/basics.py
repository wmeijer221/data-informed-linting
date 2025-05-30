from typing import Any

import pandas
import numpy
from scipy import sparse

from dille.data_loading.rapid_csv import get_loader_from_key
from dille.util.astroid.call_name import get_function_id_from_call
from dille.guarantees.calculator import GuaranteeCalculationContext


def train_test_split_inherit_all_features(context: GuaranteeCalculationContext) -> Any:
    input_idx = context.output_idx // 2
    input = context.kwargs.get('arrays')
    input = input[input_idx]
    prop = context.property_helper.get_property_unsafe(
        input, context.property_name, context.target_column)
    return prop


def inherit_property(context: GuaranteeCalculationContext) -> Any:
    inherited_from = context.guarantee.variables['from_input']
    inherited_from = context.kwargs.get(inherited_from)
    prop = context.property_helper.get_property_unsafe(
        inherited_from, context.property_name, column_name=context.target_column)
    return prop


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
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
            case 'issparse':
                prop = sparse.issparse(shadow_dataset)
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")
    else:
        shadow_series = shadow_dataset[context.target_column]
        match(context.property_name):
            case "value_counts":
                prop = shadow_series.value_counts()
                return prop
            case "mean":
                prop = shadow_series.mean()
            case 'l2_norm':
                prop = numpy.linalg.norm(shadow_series)
            case 'dtype':
                prop = shadow_series.dtype
            case 'nunique':
                prop = shadow_series.nunique()
            case 'shape':
                prop = shadow_series.shape
            case 'min':
                prop = shadow_series.min()
            case 'max':
                prop = shadow_series.max()
            case 'shapiro':
                return None
            case 'anderson':
                return None
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")

    return prop
