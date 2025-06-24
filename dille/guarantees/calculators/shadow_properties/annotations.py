

from collections.abc import Callable
from enum import Enum
from typing import TypeVar

import pandas

from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.calculators.shadow_properties.helper import preprocess_for_numerical_operation

IS_PROP_CALCULATOR_FLAG = "_is_property_calculator"

T = TypeVar('T')

Data = pandas.Series | pandas.DataFrame
PropertyCalculator = Callable[[Data], T]


class CalculatorType(Enum):
    Series = 1
    DataFrame = 2
    SeriesOrDataFrame = 3


def shadow_property(
    rule_type: CalculatorType = CalculatorType.Series,
    is_numerical: bool = False,
    with_context: bool = False,
    with_dataset: bool = False
) -> PropertyCalculator:
    assert not is_numerical or (is_numerical and rule_type == CalculatorType.Series), \
        f"You cannot set {is_numerical=} when {rule_type=}"

    def decorator(property_calculator: PropertyCalculator):
        def wrapper(context: GuaranteeCalculationContext, data: Data) -> bool:
            if rule_type == CalculatorType.DataFrame:
                assert context.target_column is None, \
                    f"When {rule_type=}, target column cannot be set"
            elif rule_type == CalculatorType.Series:
                assert context.target_column is not None, \
                    f"When {rule_type=}, target column must be set"
            # Preprocessing
            dataset = data
            if rule_type == CalculatorType.Series and isinstance(data, pandas.DataFrame):
                data = data[context.target_column]
            if rule_type == CalculatorType.Series and is_numerical:
                data = preprocess_for_numerical_operation(data)
            # Calculation
            kwargs = dict()
            if with_context:
                kwargs['context'] = context
            if with_dataset:
                kwargs['dataset'] = dataset
            prop = property_calculator(data, **kwargs)
            return prop
        calculator = wrapper
        setattr(calculator, IS_PROP_CALCULATOR_FLAG, True)
        return calculator
    return decorator
