import importlib
import inspect
import logging
import pkgutil
from functools import cache
from typing import Any

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.data_loader import get_loader_from_config
from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import IS_PROP_CALCULATOR_FLAG, PropertyCalculator
from dille.util.serialization.object_proxy import ObjectProxy
from dille.util.serialization.pandas_object_proxy import build_pandas_object_proxy_from, is_supported_pandas_object
from dille.util.typing import is_standard_object

logger = logging.getLogger(__name__)

SHADOW_DS_KEY = "_dille_shadow_dataset"
SUBPACKAGE_NAME = "dille.guarantees.calculators.shadow_properties.properties"


class ShadowPropertyException(DilleException):
    # TODO: Rename this (the whole script, etc.); 'shadow' is nondescriptive...
    pass


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
    # NOTE: DON'T RENAME THIS METHOD. WE USE IT IN GUARANTEES; SPECIFIED AS A STRING...
    logger.debug(f'Attempting to calculate property "{context.property_name}" with shadow')
    # Grab the property from the stored file.
    calculators = _load_property_calculators()
    prop_calculator = _get_property_calculator(context)
    if context.property_name not in calculators:
        raise ShadowPropertyException("Could not find property calculator", context)
    calculator = calculators[context.property_name]
    try:
        raw_prop = prop_calculator.calculate(calculator, context)
    except Exception as ex:
        raise ShadowPropertyException("Property calculation raised an exception", context) from ex
    prop = _wrap_up_object(raw_prop)
    logger.debug(f'Successfully calculated property "{context.property_name}" with shadow')
    return prop


@cache
def _load_property_calculators() -> dict[str, PropertyCalculator]:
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


def _get_property_calculator(context: GuaranteeCalculationContext) -> BasePandasReadCSVPropertyCalculator:
    # TODO: Do this without tattooing the AST node; that's much easier
    # for typing and tracing and such.
    if hasattr(context.call_node, SHADOW_DS_KEY):
        prop_calculator = getattr(context.call_node, SHADOW_DS_KEY)
        return prop_calculator
    prop_calculator = get_loader_from_config(context.config)
    try:
        prop_calculator.load_dataframe(context)
    except Exception as ex:
        raise ShadowPropertyException("Loading shadow dataset raised an exception", context) from ex
    setattr(context.call_node, SHADOW_DS_KEY, prop_calculator)
    logger.info(f"Loaded new shadow dataset {prop_calculator}")
    return prop_calculator


def _wrap_up_object(raw_prop):
    # Wrapping the property if necessary.
    if is_standard_object(raw_prop) or isinstance(raw_prop, ObjectProxy):
        return raw_prop
    # Wrapping it as pandas object.
    if is_supported_pandas_object(obj=raw_prop):
        prop = build_pandas_object_proxy_from(obj=raw_prop)
        return prop
    # Wrapping it as a regular object.
    try:
        # NOTE Debugging tip: if it fails due to a recursion thing, just wrap
        # the obj in a `PandasSeriesObjectProxy`, if that doesn't work in a
        # `PandasDataFrameObjectProxy`. After that, idk.
        prop = ObjectProxy(obj=raw_prop)
        return prop
    except Exception as ex:
        raise ShadowPropertyException("Wrapping property raised an exception", raw_prop) from ex
