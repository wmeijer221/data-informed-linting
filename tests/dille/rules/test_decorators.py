from typing import Type, cast
from unittest.mock import patch

import pytest
from astroid import nodes, parse

from dille.astroid_tools.kwargs.node_kwarg_resolver import NodeKwargResolver
from dille.base.checker_state import CheckerState
from dille.rules import decorators
from dille.rules.dataframe_rule import dataframe_rule
from dille.rules.decorators import get_rules_from_object, multi_rule, rule
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule import Rule
from dille.tracing.call_tracer import CallTracer
from dille.tracing.data_tracer import DataTracer
from dille.tracing.property_resolver import PropertyResolver


class FakeKwargs:
    def __init__(self, values: dict[str, nodes.NodeNG]):
        self._values = values

    def get(self, keyword: str) -> nodes.NodeNG:
        return self._values[keyword]

    def get_node(self, keyword: str) -> nodes.NodeNG:
        return self._values[keyword]


class FakePropertyResolver:
    def get_property(self, node: nodes.NodeNG, property: str, prop_type: Type):
        assert property == "columns"
        assert isinstance(node, nodes.Const)
        return {"first": ["a", "b"], "second": ["c"]}[node.value]


def _context() -> RuleEvaluationContext:
    expression = parse("function()").body[0]
    assert isinstance(expression, nodes.Expr)
    call_node = expression.value
    assert isinstance(call_node, nodes.Call)
    rule = Rule(id="TEST-1", name="test", api_endpoint="test", evaluator=lambda _: True)
    state = CheckerState()
    state.property_resolver = cast(PropertyResolver, FakePropertyResolver())
    state.call_tracer = cast(CallTracer, None)
    state.data_tracer = cast(DataTracer, None)
    state.node_kwarg_resolver = cast(NodeKwargResolver, FakeKwargResolver())
    return RuleEvaluationContext(
        state=state,
        call_node=call_node,
        rule=rule,
    )


class FakeKwargResolver:
    def get(self, node: nodes.Call):
        return FakeKwargs({"X": nodes.Const("first"), "y": nodes.Const("second")})


def test_dataframe_rule_evaluates_all_dataframes_and_columns():
    visited: list[str] = []

    @dataframe_rule()
    def check_column(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
        visited.append(column)
        return True

    assert check_column(data_parameter=["X", "y"], context=_context())
    assert visited == ["a", "b", "c"]


def test_dataframe_rule_propagates_boolean_failure():
    @dataframe_rule()
    def check_column(data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext) -> bool:
        return column != "b"

    assert not check_column(data_parameter="X", context=_context())


def test_dataframe_rule_resets_carried_state_between_evaluations():
    received_states: list[int | None] = list()

    @dataframe_rule(count=None)
    def check_column(
        data_argument: nodes.NodeNG, column: str, context: RuleEvaluationContext, count: int | None
    ) -> tuple[bool, int]:
        received_states.append(count)
        new_count = 1 if count is None else count + 1
        return True, new_count

    assert check_column(data_parameter="X", context=_context())
    assert check_column(data_parameter="X", context=_context())
    # Each evaluation starts from the decorator's initial value, rather than the state of the previous evaluation.
    assert received_states == [None, 1, None, 1]


_SOURCE_DESCRIPTION = "Description of the source rule."


def _rules_of(func: decorators._RuleMethod) -> tuple[Rule, ...]:
    rules = get_rules_from_object(func)
    assert rules is not None
    return rules


@rule(rule_id="TEST-SRC-0001", api_endpoint="test.source")
def _source_rule(context: RuleEvaluationContext) -> bool:
    """Description of the source rule."""
    return True  # Test rule; its outcome is irrelevant.


@multi_rule(rule_id="TEST-SRC-0002", api="test", endpoints=["first", "second"])
def _source_multi_rule(context: RuleEvaluationContext) -> bool:
    """Description of the source rule."""
    return True  # Test rule; its outcome is irrelevant.


def test_rule_uses_own_docstring_without_inheritance() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.endpoint")
    def own_rule(context: RuleEvaluationContext) -> bool:
        """Own description."""
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(own_rule)
    assert new_rule.description == "Own description."


def test_rule_inherits_description_from_rule() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", inherit_description_from=_source_rule)
    def inheriting_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(inheriting_rule)
    assert new_rule.description == _SOURCE_DESCRIPTION


def test_rule_prefers_inherited_description_over_own_docstring() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", inherit_description_from=_source_rule)
    def inheriting_rule(context: RuleEvaluationContext) -> bool:
        """Own description."""
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(inheriting_rule)
    assert new_rule.description == _SOURCE_DESCRIPTION


def test_rule_inherits_description_through_chain_of_inheriting_rules() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.first", inherit_description_from=_source_rule)
    def first_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    @rule(rule_id="TEST-0002", api_endpoint="test.second", inherit_description_from=first_rule)
    def second_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(second_rule)
    assert new_rule.description == _SOURCE_DESCRIPTION


def test_rule_inherits_missing_description_as_none() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.first")
    def undocumented_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    @rule(rule_id="TEST-0002", api_endpoint="test.second", inherit_description_from=undocumented_rule)
    def inheriting_rule(context: RuleEvaluationContext) -> bool:
        """Own description."""
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(inheriting_rule)
    assert new_rule.description is None


def test_rule_inherits_description_from_multi_rule_with_warning() -> None:
    with patch.object(decorators.logger, "warning") as warning:

        @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", inherit_description_from=_source_multi_rule)
        def inheriting_rule(context: RuleEvaluationContext) -> bool:
            return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(inheriting_rule)
    assert new_rule.description == _SOURCE_DESCRIPTION
    warning.assert_called_once()


def test_rule_inherits_description_from_single_rule_without_warning() -> None:
    with patch.object(decorators.logger, "warning") as warning:

        @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", inherit_description_from=_source_rule)
        def inheriting_rule(context: RuleEvaluationContext) -> bool:
            return True  # Test rule; its outcome is irrelevant.

    warning.assert_not_called()


def test_rule_raises_value_error_when_inheriting_from_undecorated_function() -> None:
    def undecorated(context: RuleEvaluationContext) -> bool:
        """Description of an undecorated function."""
        return True  # Test function; its outcome is irrelevant.

    with pytest.raises(ValueError):

        @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", inherit_description_from=undecorated)
        def inheriting_rule(context: RuleEvaluationContext) -> bool:
            return True  # Test rule; its outcome is irrelevant.


def test_multi_rule_uses_own_docstring_without_inheritance() -> None:
    @multi_rule(rule_id="TEST-0001", api="test", endpoints=["first", "second"])
    def own_rule(context: RuleEvaluationContext) -> bool:
        """Own description."""
        return True  # Test rule; its outcome is irrelevant.

    descriptions = [new_rule.description for new_rule in _rules_of(own_rule)]
    assert descriptions == ["Own description.", "Own description."]


def test_multi_rule_inherits_description_from_rule_for_every_endpoint() -> None:
    @multi_rule(rule_id="TEST-0001", api="test", endpoints=["first", "second"], inherit_description_from=_source_rule)
    def inheriting_rule(context: RuleEvaluationContext) -> bool:
        """Own description."""
        return True  # Test rule; its outcome is irrelevant.

    descriptions = [new_rule.description for new_rule in _rules_of(inheriting_rule)]
    assert descriptions == [_SOURCE_DESCRIPTION, _SOURCE_DESCRIPTION]


def test_multi_rule_inherits_description_from_multi_rule() -> None:
    with patch.object(decorators.logger, "warning"):

        @multi_rule(rule_id="TEST-0001", api="test", endpoints=["third"], inherit_description_from=_source_multi_rule)
        def inheriting_rule(context: RuleEvaluationContext) -> bool:
            return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(inheriting_rule)
    assert new_rule.description == _SOURCE_DESCRIPTION


def test_multi_rule_raises_value_error_when_inheriting_from_undecorated_function() -> None:
    def undecorated(context: RuleEvaluationContext) -> bool:
        """Description of an undecorated function."""
        return True  # Test function; its outcome is irrelevant.

    with pytest.raises(ValueError):

        @multi_rule(rule_id="TEST-0001", api="test", endpoints=["first"], inherit_description_from=undecorated)
        def inheriting_rule(context: RuleEvaluationContext) -> bool:
            return True  # Test rule; its outcome is irrelevant.


def test_rule_keeps_registered_evaluator_when_inheriting_description() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", inherit_description_from=_source_rule)
    def inheriting_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(inheriting_rule)
    assert new_rule.evaluator is inheriting_rule
    assert new_rule.name == "inheriting_rule"


def test_rules_require_no_look_ahead_by_default() -> None:
    rules = [*_rules_of(_source_rule), *_rules_of(_source_multi_rule)]

    assert [new_rule.requires_look_ahead for new_rule in rules] == [False, False, False]


def test_rule_declares_look_ahead() -> None:
    @rule(rule_id="TEST-0001", api_endpoint="test.endpoint", requires_look_ahead=True)
    def look_ahead_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    (new_rule,) = _rules_of(look_ahead_rule)
    assert new_rule.requires_look_ahead is True


def test_multi_rule_declares_look_ahead_for_every_endpoint() -> None:
    @multi_rule(rule_id="TEST-0001", api="test", endpoints=["first", "second"], requires_look_ahead=True)
    def look_ahead_rule(context: RuleEvaluationContext) -> bool:
        return True  # Test rule; its outcome is irrelevant.

    assert [new_rule.requires_look_ahead for new_rule in _rules_of(look_ahead_rule)] == [True, True]
