import ast
from pathlib import Path

from dille.rules.rule_registry import RuleRegistry
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.no_rules import NO_RULES

_TESTS_DIRECTORY = Path(__file__).parents[1]
_NO_RULES_MODULE = _TESTS_DIRECTORY.joinpath("util", "no_rules.py")


class TestNoRules(DilleCheckerTestCase):
    """`NO_RULES` selects no rule, neither of the rule definition packages nor of the rules that tests define."""

    RUN_SAFE = False
    TARGET_RULES = NO_RULES

    def test_selects_no_rules_of_the_definition_packages(self) -> None:
        discovered_rules = RuleRegistry()
        discovered_rules.discover_many_packages(self.checker.state.config.rule_definition_packages)

        selected_rules = self.checker.state.rule_registry.all()

        assert len(discovered_rules.all()) > 0, "test code error: no rules were discovered"
        assert selected_rules == list(), [rule.id for rule in selected_rules]

    def test_no_string_in_the_tests_starts_with_its_prefixes(self) -> None:
        # The rules that tests define and inject (`TEST_RULES`) aren't in the definition packages, and the test modules
        # can't be imported all at once to discover them. Their IDs are strings in the test modules, so any string that
        # starts with a prefix of `NO_RULES` is reported.
        prefixed_strings = [
            (str(path.relative_to(_TESTS_DIRECTORY)), string)
            for path in sorted(_TESTS_DIRECTORY.rglob("*.py"))
            if path != _NO_RULES_MODULE
            for string in _find_strings_with_prefixes(path, prefixes=NO_RULES)
        ]

        assert prefixed_strings == list(), prefixed_strings


def _find_strings_with_prefixes(path: Path, *, prefixes: list[str]) -> list[str]:
    """Return the string literals in the module at `path` that start with any of `prefixes`."""
    module = ast.parse(path.read_text())
    strings = [
        node.value
        for node in ast.walk(module)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith(tuple(prefixes))
    ]
    return strings
