"""Class which test ChainIndexingPandasChecker."""

from collections.abc import Sequence, Callable
import inspect
from typing import get_type_hints

from dille.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule
from dille.util.dynamic_imports import import_object
from dille.util.json_directory_reader import JsonDirectoryReader, filter_underscored_files


class TestRuleLoader:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        default_config = DatasetApiConflictCheckerConfig()
        reader = JsonDirectoryReader(
            default_config.rule_definition_path, path_filter=filter_underscored_files, is_nested=True)
        self.rule_reader = RuleLoader(reader)

    def test_load_rules(self):
        """Test if the ruleset is loaded correctly."""

        contracts = self.rule_reader.load_per_api_endpoint()
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Rule) for v in contracts.values() for r in v)

    def test_rule_evaluator_endpoints(self):
        rules: Sequence[Rule] = self.rule_reader.load()
        for rule in rules:
            if rule.evaluator_function is None:
                continue

            # Method is callable
            method = import_object(rule.evaluator_function)
            assert isinstance(
                method, Callable), "The evaluator must be a method"

            # Input parameter
            sig = inspect.signature(method)
            params = list(sig.parameters.values())
            assert len(
                params) == 1, "You can only have one parameter for an evaluation function."
            param = params[0].name
            hints = get_type_hints(method)
            param_type = hints[param]
            assert param_type is RuleEvaluationContext, "Input parameter must be `RuleEvaluationContext`"

            # Return type
            return_type = hints["return"]
            assert return_type is bool, "Return type must be bool"

    def test_unique_ids(self):
        rules: Sequence[Rule] = self.rule_reader.load()
        passed = set()
        for rule in rules:
            assert rule.id not in passed, f"Rule ID '{rule.id}' is used twice"
            passed.add(rule.id)
