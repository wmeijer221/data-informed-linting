import importlib
from collections.abc import Callable
import inspect
import pkgutil
import logging
from typing import Any

from functools import cache
import pandas

from dille.data_loading.rapid_csv import get_loader_from_key
from dille.util.astroid.call_interface import get_function_id_from_call
from dille.util.util import is_standard_object
from dille.util.serialization.object_proxy import ObjectProxy
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import IS_PROP_CALCULATOR_FLAG

logger = logging.getLogger(__name__)

SHADOW_DS_KEY = "_dille_shadow_dataset"
SUBPACKAGE_NAME = "dille.guarantees.calculators.shadow_properties.properties"


class ShadowPropertyException(Exception):
    pass


@cache
def _load_property_calculators() -> dict[str, Callable]:
    """Loads all data generator methods."""
    subpackage = importlib.import_module(SUBPACKAGE_NAME)
    subpackage_path = subpackage.__path__

    property_calculators = dict()
    for module_info in pkgutil.iter_modules(subpackage_path):
        module_name = f"{SUBPACKAGE_NAME}.{module_info.name}"
        module = importlib.import_module(module_name)
        for name, func in inspect.getmembers(module, inspect.isfunction):
            is_generator = getattr(func, IS_PROP_CALCULATOR_FLAG, False)
            if not is_generator:
                continue
            if name in property_calculators:
                raise ValueError(f"Duplicate data generator name: '{name}'")
            property_calculators[name] = func
    logger.info(f"Loaded {len(property_calculators)} property calculators")
    return property_calculators


def _get_shadow_dataset(context: GuaranteeCalculationContext):
    if hasattr(context.call_node, SHADOW_DS_KEY):
        shadow_dataset = getattr(context.call_node, SHADOW_DS_KEY)
    else:
        func_id = get_function_id_from_call(context.call_node)
        loader = get_loader_from_key(func_id)
        try:
            shadow_dataset: pandas.DataFrame = loader(context.call_node)
        except Exception as ex:
            raise ShadowPropertyException(
                f'Loading shadow dataset failed with "{func_id}"',
                func_id, ex)
        setattr(context.call_node, SHADOW_DS_KEY, shadow_dataset)
    return shadow_dataset


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
    calculators = _load_property_calculators()
    if context.property_name not in calculators:
        raise ShadowPropertyException(
            f'Could not find property calculator for "{context.property_name}"', context.property_name)
    calculator = calculators[context.property_name]
    shadow_dataset = _get_shadow_dataset(context)
    try:
        prop = calculator(context, shadow_dataset)
    except Exception as ex:
        raise ShadowPropertyException(
            f"Calculating shadow property with {context} failed.", context, ex)
    if not is_standard_object(prop) and not isinstance(prop, ObjectProxy):
        try:
            # NOTE Debugging tip: if it fails due to a recursion thing, just wrap
            # the obj in a `PandasSeriesObjectProxy`, if that doesn't work in a
            # `PandasDataFrameObjectProxy`. After that, idk.
            prop = ObjectProxy(obj=prop)
        except Exception as ex:
            raise ShadowPropertyException(
                f"Failed wrapping property {context.property_name} into ObjectProxy", context.property_name, ex)
    return prop
