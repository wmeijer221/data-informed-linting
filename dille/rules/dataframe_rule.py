import functools
from typing import Any, Callable, Concatenate, ParamSpec, Tuple

import astroid.nodes as nodes

from dille.astroid_tools.kwargs.enriched_kwargs import EnrichedKwargs
from dille.rules.evaluator import RuleEvaluationContext

P = ParamSpec("P")


def dataframe_rule(*decorator_args, **decorator_kwargs):
    """
    Decorator for rules that apply to dataframes; i.e., on methods with parameters that
    have multiple columns, all of which need to satisfy some shared constraint.
    """
    if len(decorator_args) == 1:
        raise RuntimeError(f"Use @dataframe_rule() instead of @dataframe_rule in the definition of {decorator_args[0]}.")

    def _dataframe_rule_decorator(
        rule_method: Callable[Concatenate[nodes.NodeNG, str, P], bool | Tuple[bool, Tuple[Any, ...]]],
    ):
        @functools.wraps(rule_method)
        def _dataframe_rule_wrapper(data_parameter: str | list[str], **rule_kwargs) -> bool:
            passed = _evaluate_rule_for_dataframe(rule_method, data_parameter, rule_kwargs, decorator_kwargs)
            return passed

        return _dataframe_rule_wrapper

    return _dataframe_rule_decorator


def _evaluate_rule_for_dataframe(
    rule_method: Callable[..., bool | Tuple[bool, Tuple[Any, ...]]],
    data_parameter: str | list[str],
    rule_kwargs: dict[str, Any],
    decorator_kwargs: dict[str, Any],
) -> bool:
    """
    Iterates through all relevant referenced dataframes and validates
    whether they follow the set prerequisite.
    """
    context = rule_kwargs.get("context", None)
    if not isinstance(context, RuleEvaluationContext):
        raise TypeError("context must be of type RuleEvaluationContext, not", type(context))

    # Collects all input variables to which the rule applies.
    if isinstance(data_parameter, str):
        data_parameter = [data_parameter]
    data_arguments = list()
    kwargs = context.state.node_kwarg_resolver.get(context.call_node)
    for parameter in data_parameter:
        arguments = _get_data_arguments(kwargs, parameter=parameter)
        data_arguments.extend(arguments)

    # The decorator kwargs are the initial values of the state that is carried between columns (e.g., a
    # running minimum). They are copied so every evaluation starts from these initial values, rather than
    # from the state left behind by a previous evaluation (of this rule or of another rule sharing the evaluator).
    evaluation_state = dict(decorator_kwargs)

    # Evaluates the rule for each column in each dataframe.
    for df_name in data_arguments:
        columns = context.state.property_resolver.get_property(node=df_name, property="columns", prop_type=list[str])
        for column in columns:
            # TODO: One failing column aborts the evaluation of all columns; evaluate each column in a safe-wrapped method
            # instead (#103).
            merged_kwargs = {**rule_kwargs, **evaluation_state}
            results = rule_method(df_name, column, **merged_kwargs)
            if isinstance(results, bool):
                passed = results
                new_kwargs = list()
            else:
                passed, *new_kwargs = results
            if not passed:
                return False
            for key, value in zip(evaluation_state.keys(), new_kwargs, strict=True):
                evaluation_state[key] = value
    return True


def _get_data_arguments(kwargs: EnrichedKwargs, *, parameter: str) -> list[nodes.NodeNG]:
    """
    Returns the arguments of a data parameter as they appear at the call (see `EnrichedKwargs.get_node`), so that their
    properties include the columns that are assigned before the call. A `*args` parameter holds several arguments.
    """
    arguments = kwargs.get(keyword=parameter)
    if isinstance(arguments, list):
        # `EnrichedKwargs.get` leaves the arguments of an `*args` parameter as they appear at the call.
        return arguments
    argument = kwargs.get_node(keyword=parameter)
    arguments = [argument]
    return arguments
