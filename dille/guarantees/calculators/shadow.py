import logging
from typing import Any

import pandas
import numpy
from scipy import sparse, stats

from dille.data_loading.rapid_csv import get_loader_from_key
from dille.util.astroid.call_interface import get_function_id_from_call
from dille.util.util import is_standard_object
from dille.util.serialization.object_proxy import ObjectProxy
from dille.util.serialization.pandas_object_proxy import PandasSeriesObjectProxy
from dille.guarantees.calculator import GuaranteeCalculationContext

logger = logging.getLogger(__name__)


class ShadowDatasetLoaderException(Exception):
    def __init__(self, *args):
        super().__init__(*args)


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
    SHADOW_DS_KEY = "_dille_shadow_dataset"
    if hasattr(context.call_node, SHADOW_DS_KEY):
        shadow_dataset = getattr(context.call_node, SHADOW_DS_KEY)
    else:
        func_id = get_function_id_from_call(context.call_node)
        loader = get_loader_from_key(func_id)
        try:
            shadow_dataset: pandas.DataFrame = loader(context.call_node)
        except Exception as e:
            raise ShadowDatasetLoaderException(
                f'Loading shadow dataset failed with "{func_id}"', e)
        setattr(context.call_node, SHADOW_DS_KEY, shadow_dataset)

    if context.target_column is None:
        # NOTE Debugging tip: if it fails due to a recursion thing, just wrap
        # the obj in a `PandasSeriesObjectProxy`, if that doesn't work in a
        # `PandasDataFrameObjectProxy`. After that, idk.
        match (context.property_name):
            case "shape":
                prop = shadow_dataset.shape
            case "columns":
                prop = shadow_dataset.columns
                prop = list(prop.values)
            case "issparse":
                prop = sparse.issparse(shadow_dataset)
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")
    else:
        shadow_series = shadow_dataset[context.target_column]
        match (context.property_name):
            case "value_counts":
                prop = shadow_series.value_counts()
                prop = PandasSeriesObjectProxy(obj=prop)
                return prop
            case "mean":
                prop = shadow_series.mean()
            case "std":
                prop = shadow_series.std()
            case 'sum':
                prop = shadow_series.sum()
            case "l2_norm":
                prop = numpy.linalg.norm(shadow_series.dropna())
            case "dtype":
                prop = shadow_series.dtype.name
            case "nunique":
                prop = shadow_series.nunique()
            case "shape":
                prop = shadow_series.shape
            case "min":
                prop = shadow_series.min()
            case "max":
                prop = shadow_series.max()
            case "hasna":
                prop = shadow_series.hasnans
            case "columns":
                prop = [context.target_column]
            case "shapiro":
                prop = stats.shapiro(shadow_series)
            case "anderson":
                prop = stats.anderson(shadow_series)
            case 'pearson':
                prop = dict()
                for col in shadow_dataset.columns:
                    prop[col] = shadow_series.corr(
                        shadow_dataset[col], method='pearson')
            case 'spearman':
                prop = dict()
                for col in shadow_dataset.columns:
                    prop[col] = shadow_series.corr(
                        shadow_dataset[col], method='spearman')
            case 'kendall':
                prop = dict()
                for col in shadow_dataset.columns:
                    prop[col] = shadow_series.corr(
                        shadow_dataset[col], method='kendall')
            case "is_parseable_to_numeric":
                return ~pandas.to_numeric(shadow_series, errors="coerce").isna().all()
            case _:
                raise ValueError(
                    f"Cannot calculate property '{context.property_name}' for shadow dataset")

    if not is_standard_object(prop) and not isinstance(prop, ObjectProxy):
        try:
            prop = ObjectProxy(obj=prop)
        except Exception as e:
            logger.error(e)
            raise e

    return prop
