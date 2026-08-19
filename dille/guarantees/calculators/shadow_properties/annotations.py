from collections.abc import Callable
from enum import Enum
from typing import Any, TypeAlias, TypeVar

import pandas

from dille.exceptions.dille_exception import DilleException
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.helper import preprocess_for_numerical_operation

IS_PROP_CALCULATOR_FLAG = "__dille_is_property_calculator"
PROP_CALCULATOR_NAME = "__dille_property_calculator_name"

T = TypeVar("T")

PropertyCalculator: TypeAlias = Callable[[GuaranteeCalculationContext, pandas.DataFrame], Any]
_Data: TypeAlias = pandas.Series | pandas.DataFrame
_InnerPropertyCalculator: TypeAlias = Callable[[_Data], T]


class CalculatorType(Enum):
    Series = 1
    DataFrame = 2
    SeriesOrDataFrame = 3


def shadow_property(
    rule_type: CalculatorType = CalculatorType.Series,
    is_numerical: bool = False,
    with_context: bool = False,
    with_dataset: bool = False,
) -> PropertyCalculator:
    if is_numerical and rule_type != CalculatorType.Series:
        raise DilleException(f"You cannot set {is_numerical=} when {rule_type=}")

    def decorator(property_calculator: _InnerPropertyCalculator):
        def wrapper(context: GuaranteeCalculationContext, data: _Data) -> Any:
            if rule_type == CalculatorType.DataFrame:
                if context.target_column is not None:
                    raise DilleException(f"When {rule_type=}, target column cannot be set")
            elif rule_type == CalculatorType.Series:
                if context.target_column is None:
                    raise DilleException(f"When {rule_type=}, target column must be set")
            # Preprocessing
            dataset = data
            if rule_type == CalculatorType.Series and isinstance(data, pandas.DataFrame):
                data = data[context.target_column]
            if rule_type == CalculatorType.Series and is_numerical:
                data = preprocess_for_numerical_operation(data)
            # Calculation
            kwargs = dict()
            if with_context:
                kwargs["context"] = context
            if with_dataset:
                kwargs["dataset"] = dataset
            prop = property_calculator(data, **kwargs)
            return prop

        calculator = wrapper
        setattr(calculator, IS_PROP_CALCULATOR_FLAG, True)
        name = f"{property_calculator.__module__}.{property_calculator.__qualname__}"
        setattr(calculator, PROP_CALCULATOR_NAME, name)
        return calculator

    return decorator
