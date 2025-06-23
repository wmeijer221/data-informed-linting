from collections.abc import Callable, Sequence
from typing import TypeVar

import astroid

from dille.properties.property_helper import NoSuchProperty
from dille.rules.evaluator import RuleEvaluationContext

T = TypeVar('T')


def dataframe_rule(*args, **kwargs) -> Callable[[RuleEvaluationContext], bool]:
    """
    Decorator for rules that apply to dataframes; i.e., on methods with parameters that
    have multiple columns, all of which need to satisfy some (shared) constraint.
    """
    if len(args) == 1:
        raise ValueError(
            f"Use @dataframe_rule() instead of @dataframe_rule in the definition of {args[0]}.")

    def decorator(rule_method: Callable[[RuleEvaluationContext, astroid.NodeNG, str], T]):
        def wrapper(context: RuleEvaluationContext) -> bool:
            dataframes = context.rule.get_variable("target")
            if not isinstance(dataframes, Sequence) or isinstance(dataframes, str):
                dataframes = [dataframes]
            # Collects all input variables to which the rule applies.
            for df1 in dataframes:
                df1 = context.kwargs.get(df1)
                # If the parameters is an *args, it's a sequence.
                if not isinstance(df1, Sequence):
                    df1 = [df1]
                for df2 in df1:
                    # Applies the rule to each column.
                    columns = context.property_helper.get_property_unsafe(
                        df2, 'columns')
                    if isinstance(columns, NoSuchProperty):
                        raise ValueError(f'Could not get columns: {columns._msg}')
                    for column in columns:
                        if len(kwargs) == 0:
                            passed = rule_method(context, df2, column)
                            new_kwargs = []
                        else:
                            passed, *new_kwargs = rule_method(
                                context, df2, column, **kwargs)
                        if not passed:
                            return False
                        for key, value in zip(kwargs.keys(), new_kwargs):
                            kwargs[key] = value
            return True
        return wrapper
    return decorator
