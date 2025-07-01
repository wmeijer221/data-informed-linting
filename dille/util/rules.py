from collections.abc import Callable, Sequence, Mapping
from typing import TypeVar, Any, Optional

import astroid

from dille.properties.property_helper import NoSuchProperty
from dille.rules.evaluator import RuleEvaluationContext


T = TypeVar("T")
RuleMethod = Callable[
    [RuleEvaluationContext, astroid.NodeNG, Optional[str]],
    T
]

# Specifies the name of the data (as a string) parameter that is targeted.
TARGET_DF_KEY = "target"
# Specifies the property name (as a string) used to extract column names.
COLUMNS_KEY = "columns"
# Specifies whether we only evaluate the rule for the first column;
# this is disabled by default (specified as a boolean).
EVAL_ONE_SHOT_KEY = "evaluate_one_shot"
# Specifies whether we ignore the columns, and just evaluate the rule for the
# whole dataset instead (specified as a boolean).
IGNORE_COLUMNS_KEY = "ignore_columns"


def _evaluate_rule_for_columns(
    context: RuleEvaluationContext,
    rule_method: RuleMethod,
    kwargs: Mapping[str, Any],
    df_name: astroid.NodeNG
) -> bool:
    """
    Iterates through the columns of a dataframe and validates whether
    they follow the set prerequisites, or if the first of them does if
    `evaluate_one_shot=True`.
    """
    columns = context.property_helper.get_property_unsafe(
        df_name, COLUMNS_KEY)
    if isinstance(columns, NoSuchProperty):
        raise ValueError(f"Could not get columns: {columns._msg}")
    if context.rule.safe_get_variable(EVAL_ONE_SHOT_KEY, False):
        columns = [columns[0]]

    for column in columns:
        if len(kwargs) == 0:
            passed = rule_method(context, df_name, column)
            new_kwargs = []
        else:
            passed, *new_kwargs \
                = rule_method(context, df_name, column, **kwargs)
        if not passed:
            return False
        for key, value in zip(kwargs.keys(), new_kwargs):
            kwargs[key] = value
    return True


def _evaluate_rule_for_dataframe(
        context: RuleEvaluationContext,
        rule_method: RuleMethod,
        kwargs: Mapping[str, Any]
) -> bool:
    """
    Iterates through all relevant referenced dataframes and validates
    whether they follow the set prerequisite. 
    """
    dataframes = context.rule.get_variable(TARGET_DF_KEY)
    if not isinstance(dataframes, Sequence) or isinstance(dataframes, str):
        dataframes = [dataframes]
    # Collects all input variables to which the rule applies.
    for df_names in dataframes:
        df_names = context.kwargs.get(df_names)
        # If the parameters is an *args, it's a sequence.
        if not isinstance(df_names, Sequence):
            df_names = [df_names]
        for df_name in df_names:
            if context.rule.safe_get_variable(IGNORE_COLUMNS_KEY, False):
                passed = rule_method(context, df_name, None, **kwargs)
            else:
                passed = _evaluate_rule_for_columns(
                    context, rule_method, kwargs, df_name)
            if not passed:
                return False
    return True


def dataframe_rule(*args, **kwargs) -> Callable[[RuleEvaluationContext], bool]:
    """
    Decorator for rules that apply to dataframes; i.e., on methods with parameters that
    have multiple columns, all of which need to satisfy some (shared) constraint.
    """
    if len(args) == 1:
        raise ValueError(f"Use @dataframe_rule() instead of @dataframe_rule"
                         + "in the definition of {args[0]}.")

    def decorator(rule_method: RuleMethod):
        def wrapper(context: RuleEvaluationContext) -> bool:
            passed = _evaluate_rule_for_dataframe(context, rule_method, kwargs)
            return passed
        return wrapper
    return decorator
