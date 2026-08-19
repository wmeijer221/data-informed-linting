import importlib
import inspect
import logging
import pkgutil
from typing import Any

from dille.data_loading.base_pandas_loader import BasePandasReadCSVPropertyCalculator
from dille.data_loading.data_loader import get_csv_loader_from_config
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.annotations import IS_PROP_CALCULATOR_FLAG, PropertyCalculator
from dille.util.serialization.object_proxy import ObjectProxy
from dille.util.serialization.pandas_object_proxy import build_pandas_object_proxy_from, is_supported_pandas_object
from dille.util.typing import is_standard_object

logger = logging.getLogger(__name__)


_DEFAULT_SUBPACKAGE_NAME = "dille.guarantees.calculators.shadow_properties.properties"


class DatasetCalculator:
    def __init__(self, subpackage_name: str = _DEFAULT_SUBPACKAGE_NAME) -> None:
        self._csv_calculators: dict[int, BasePandasReadCSVPropertyCalculator] = dict()
        self._calculator_methods = _load_property_calculators(subpackage_name)

    def get_csv_calculators(self) -> list[BasePandasReadCSVPropertyCalculator]:
        calcs = list(self._csv_calculators.values())
        return calcs

    def calculate_properties(self, context: GuaranteeCalculationContext) -> Any:
        assert context.property_name in self._calculator_methods, context.property_name
        logger.debug(f'Attempting to calculate property "{context.property_name}" with shadow')
        # Grab the property from the stored file.
        prop_calculator = self._get_property_calculator(context)
        calculator = self._calculator_methods[context.property_name]
        raw_prop = prop_calculator.calculate(calculator, context)
        prop = _wrap_up_object(raw_prop)
        logger.debug(f'Successfully calculated property "{context.property_name}" with shadow')
        return prop

    def _get_property_calculator(self, context: GuaranteeCalculationContext) -> BasePandasReadCSVPropertyCalculator:
        """Gets the cached calculator if it exists, and otherwise builds it."""
        key = id(context.node)
        if key in self._csv_calculators:
            return self._csv_calculators[key]
        # We build one
        prop_calculator = get_csv_loader_from_config(context.config)
        prop_calculator.load_dataframe(context)
        self._csv_calculators[key] = prop_calculator
        logger.info(f"Loaded new dataset calculator {type(prop_calculator)}")
        return prop_calculator


_SINGLETON_PROP_CALCULATOR: "DatasetCalculator | None" = None


def load_property_calculator() -> DatasetCalculator:
    """
    Constructs singleton property calculator if none exists yet,
    and returns singleton afterwards.
    """
    global _SINGLETON_PROP_CALCULATOR
    if _SINGLETON_PROP_CALCULATOR is None:
        _SINGLETON_PROP_CALCULATOR = DatasetCalculator()
    return _SINGLETON_PROP_CALCULATOR


def reset_property_calculator():
    global _SINGLETON_PROP_CALCULATOR
    _SINGLETON_PROP_CALCULATOR = None


def calculate_properties_with_shadow(context: GuaranteeCalculationContext) -> Any:
    """Endpoint that can be specified in contracts to invoke this rule."""
    # NOTE: DON'T RENAME THIS METHOD. WE USE IT IN GUARANTEES; SPECIFIED AS A STRING...
    calculator = load_property_calculator()
    prop = calculator.calculate_properties(context)
    return prop


def _load_property_calculators(package_name: str) -> dict[str, PropertyCalculator]:
    """Loads all data generator methods from package."""
    subpackage = importlib.import_module(package_name)
    subpackage_path = subpackage.__path__

    property_calculators = dict()
    for module_info in pkgutil.iter_modules(subpackage_path):
        module_name = f"{package_name}.{module_info.name}"
        module = importlib.import_module(module_name)
        for calc_name, calc_func in inspect.getmembers(module, inspect.isfunction):
            is_generator = getattr(calc_func, IS_PROP_CALCULATOR_FLAG, False)
            if not is_generator:
                continue
            assert calc_name not in property_calculators, calc_name
            property_calculators[calc_name] = calc_func
    logger.info(f"Loaded {len(property_calculators)} property calculators")
    return property_calculators


def _wrap_up_object(raw_prop: Any) -> ObjectProxy:
    """Turns any object into a serializable ObjectProxy object."""
    # Wrapping the property if necessary.
    if is_standard_object(raw_prop) or isinstance(raw_prop, ObjectProxy):
        return raw_prop
    # Wrapping it as pandas object.
    if is_supported_pandas_object(obj=raw_prop):
        prop = build_pandas_object_proxy_from(obj=raw_prop)
        return prop
    # Wrapping it as a regular object.
    # NOTE Debugging tip: if it fails due to a recursion thing, just wrap
    # the obj in a `PandasSeriesObjectProxy`, if that doesn't work in a
    # `PandasDataFrameObjectProxy`. After that, idk.
    prop = ObjectProxy(obj=raw_prop)
    return prop
