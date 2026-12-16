"""
Specifies that violations are reported at their location in the original (untransformed)
source code rather than at their location in the transformed code that is analyzed.
"""

import ast
import os
from collections.abc import Iterator
from pathlib import Path
from textwrap import dedent
from unittest.mock import patch

import astroid
import astroid.nodes as nodes
import pytest
from pylint.interfaces import UNDEFINED
from pylint.message import Message
from pylint.typing import MessageLocationTuple

from dille.api import _restore_original_paths, analyze
from dille.ast_transformation.origin import SourceSpan
from dille.ast_transformation.transform import preprocess_pyfile
from dille.rules.decorators import rule
from dille.rules.definitions.sklearn.ensemble.RandomForestClassifier import no_huge_forest
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.rule_result import RuleResult
from tests.util.ast_node_finder import find_node, string_match
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.regex_message_test import RegexMessageTest, assert_adds_messages_strict

HUGE_FOREST_RULE_ID = "RFC-0017"
DEFERRED_HUGE_FOREST_RULE_ID = "TEST-LT-0001"
RELATING_RULE_ID = "TEST-LT-0002"

# Loop unrolling yields three copies of the constructor call, two of which violate the rule.
UNROLLED_SOURCE = dedent("""\
    from sklearn.ensemble import RandomForestClassifier as RF

    for n_trees in [10, 2000, 3000]:
        forest = RF(
            n_estimators=n_trees)
    """)
UNROLLED_CALL = "RF(n_estimators=n_trees)"

# Expanding the import and extracting the argument move both calls, so neither is analyzed at its original location.
FIT_SOURCE = dedent("""\
    from sklearn.ensemble import RandomForestClassifier as RF

    forest = RF(
        n_estimators=10)
    forest.fit(X, y)
    """)
FIT_CALL = "forest.fit(X, y)"
FIT_CONSTRUCTOR_CALL = "RF(n_estimators=10)"


@rule(
    rule_id=DEFERRED_HUGE_FOREST_RULE_ID,
    api_endpoint="sklearn.ensemble.RandomForestClassifier",
    tags=["test"],
    requires_look_ahead=True,
)
def deferred_no_huge_forest(context: RuleEvaluationContext) -> bool:
    """RFC-0017, evaluated after the module is traced instead of at its call."""
    return no_huge_forest(context)


@rule(rule_id=RELATING_RULE_ID, api_endpoint="sklearn.ensemble.RandomForestClassifier.fit", tags=["test"])
def fails_relating_the_call_and_the_constructor(context: RuleEvaluationContext) -> RuleResult:
    """Fails at every `fit`, relating the `fit` and the constructor of the fitted forest."""
    constructor = context.state.call_tracer.get_constructor_of(context.call_node)
    result = RuleResult(passed=False, related_nodes=(context.call_node, constructor))
    return result


@pytest.fixture(autouse=True)
def keep_logging_configuration() -> Iterator[None]:
    """
    `analyze` reconfigures the root logger (`logging.basicConfig(..., force=True)`) with level FATAL,
    which would silence the logs that later tests (e.g., `tests/dille/rules/test_bulk.py`) inspect.
    """
    with patch("dille.api._configure_logger"):
        yield


def _original_call_span(source: str, call_code: str) -> SourceSpan:
    """Returns the span of the unique call in the original source that unparses to `call_code`."""
    matches = [
        SourceSpan.of(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and ast.unparse(node) == call_code
    ]
    assert len(matches) == 1, f"Expected exactly one call matching {call_code!r}, found {len(matches)}."
    span = matches[0]
    return span


def _expected_message_at(span: SourceSpan, *, msg_id_pattern: str = HUGE_FOREST_RULE_ID) -> RegexMessageTest:
    expected = RegexMessageTest(
        msg_id_pattern=msg_id_pattern,
        line=span.lineno,
        col_offset=span.col_offset,
        end_line=span.end_lineno,
        end_col_offset=span.end_col_offset,
    )
    return expected


def _transform_and_parse(source: str, directory: Path) -> nodes.Module:
    """Transforms the source the same way the analysis does, returning the analyzed module."""
    original_path = directory.joinpath("original", "script.py")
    original_path.parent.mkdir()
    original_path.write_text(source, encoding="utf-8")
    transformed_path = directory.joinpath("transformed", "script.py")
    transformed_path.parent.mkdir()
    preprocess_pyfile(original_path, transformed_path)
    transformed_code = transformed_path.read_text(encoding="utf-8")
    module = astroid.parse(transformed_code, path=str(transformed_path))
    return module


class TestReportedViolationLocations(DilleCheckerTestCase):
    RUN_SAFE = False
    TARGET_RULES = [HUGE_FOREST_RULE_ID]

    def test_reports_each_violating_copy_at_the_original_location(self, tmp_path: Path) -> None:
        module = _transform_and_parse(UNROLLED_SOURCE, tmp_path)

        self.walk(module)

        # Each copy is a separate fault, so both are reported, even though they share their location.
        expected = _expected_message_at(_original_call_span(UNROLLED_SOURCE, UNROLLED_CALL))
        assert_adds_messages_strict(self, expected, expected)

    def test_reports_violation_at_the_analyzed_location_without_source_map(self) -> None:
        source = dedent("""
            import sklearn.ensemble

            model = sklearn.ensemble.RandomForestClassifier(n_estimators=1000)
            """)

        ast_ = self.walk_script(source)

        constructor = find_node(ast_.body, string_match("RandomForestClassifier"))
        assert_adds_messages_strict(self, RegexMessageTest.from_node(HUGE_FOREST_RULE_ID, constructor.value))


class TestReportedDeferredViolationLocations(DilleCheckerTestCase):
    """A rule that requires look-ahead is reported at its call, mapped back to the original source like any rule."""

    RUN_SAFE = False
    TARGET_RULES = [DEFERRED_HUGE_FOREST_RULE_ID]
    TEST_RULES = [deferred_no_huge_forest]

    def test_reports_each_violating_copy_at_the_original_location(self, tmp_path: Path) -> None:
        module = _transform_and_parse(UNROLLED_SOURCE, tmp_path)

        self.walk(module)

        span = _original_call_span(UNROLLED_SOURCE, UNROLLED_CALL)
        expected = _expected_message_at(span, msg_id_pattern=DEFERRED_HUGE_FOREST_RULE_ID)
        assert_adds_messages_strict(self, expected, expected)


class TestReportedRelatedNodeLocations(DilleCheckerTestCase):
    """Each related node of a failed rule is mapped back to the original source."""

    RUN_SAFE = False
    TARGET_RULES = [RELATING_RULE_ID]
    TEST_RULES = [fails_relating_the_call_and_the_constructor]

    def test_reports_the_related_nodes_at_their_original_locations(self, tmp_path: Path) -> None:
        module = _transform_and_parse(FIT_SOURCE, tmp_path)

        self.walk(module)

        fit_span = _original_call_span(FIT_SOURCE, FIT_CALL)
        constructor_span = _original_call_span(FIT_SOURCE, FIT_CONSTRUCTOR_CALL)
        assert_adds_messages_strict(
            self,
            _expected_message_at(fit_span, msg_id_pattern=RELATING_RULE_ID),
            _expected_message_at(constructor_span, msg_id_pattern=RELATING_RULE_ID),
        )


def test_analyze_reports_violations_in_original_file_coordinates(tmp_path: Path) -> None:
    script_path = tmp_path.joinpath("script.py")
    script_path.write_text(UNROLLED_SOURCE, encoding="utf-8")

    messages = analyze([str(script_path)], config=dict(rule_include_prefixes=[HUGE_FOREST_RULE_ID]))

    span = _original_call_span(UNROLLED_SOURCE, UNROLLED_CALL)
    expected_location = (
        str(script_path),
        os.path.abspath(script_path),
        span.lineno,
        span.col_offset,
        span.end_lineno,
        span.end_col_offset,
    )
    locations = [
        (message.path, message.abspath, message.line, message.column, message.end_line, message.end_column)
        for message in messages
    ]
    assert locations == [expected_location, expected_location]
    assert all(message.symbol == HUGE_FOREST_RULE_ID for message in messages)


def test_analyze_reports_violations_of_same_named_files_in_their_own_file(tmp_path: Path) -> None:
    first_source = "import sklearn.ensemble\nforest = sklearn.ensemble.RandomForestClassifier(n_estimators=2000)\n"
    second_source = "import sklearn.ensemble\n\n\nforest = sklearn.ensemble.RandomForestClassifier(n_estimators=3000)\n"
    first_path = tmp_path.joinpath("first", "script.py")
    second_path = tmp_path.joinpath("second", "script.py")
    for path, source in [(first_path, first_source), (second_path, second_source)]:
        path.parent.mkdir()
        path.write_text(source, encoding="utf-8")

    messages = analyze([str(first_path), str(second_path)], config=dict(rule_include_prefixes=[HUGE_FOREST_RULE_ID]))

    locations = sorted((message.path, message.line) for message in messages)
    assert locations == [(str(first_path), 2), (str(second_path), 4)]


def _message_about(msg_id: str, path: str) -> Message:
    location = MessageLocationTuple(
        abspath=path, path=path, module="script", obj="", line=1, column=0, end_line=1, end_column=1
    )
    message = Message(msg_id=msg_id, symbol="symbol", location=location, msg="message", confidence=UNDEFINED)
    return message


def test_restores_original_path_of_dille_messages_only(tmp_path: Path) -> None:
    transformed_path = str(tmp_path.joinpath("transformed", "script.py"))
    original_path = str(tmp_path.joinpath("original", "script.py"))
    dille_message = _message_about("W5202", transformed_path)
    # E.g., a syntax error that the linter reports at its location in the transformed copy.
    linter_message = _message_about("E0001", transformed_path)

    _restore_original_paths([dille_message, linter_message], {transformed_path: original_path}, {"W5202"})

    assert (dille_message.path, dille_message.abspath) == (original_path, os.path.abspath(original_path))
    assert (linter_message.path, linter_message.abspath) == (transformed_path, transformed_path)
