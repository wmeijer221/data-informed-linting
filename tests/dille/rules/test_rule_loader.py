"""Class which test ChainIndexingPandasChecker."""

from collections.abc import Sequence, Callable
import inspect
from typing import get_type_hints

import astroid

from dille.base.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.rules.evaluator import RuleEvaluationContext
from dille.rules.loading import RuleLoader
from dille.rules.rule import Rule
from dille.util.dynamic_imports import import_object
from dille.util.json_directory_reader import JsonDirectoryReader, filter_underscored_files
from dille.astroid.kwargs import extract_call_arguments
from dille.astroid.function_interface import get_function_interface


class TestRuleLoader:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        default_config = DatasetApiConflictCheckerConfig()
        reader = JsonDirectoryReader(
            default_config.rule_definition_path, path_filter=filter_underscored_files, is_nested=True
        )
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
            assert isinstance(method, Callable), "The evaluator must be a method"

            # Input parameter
            sig = inspect.signature(method)
            params = list(sig.parameters.values())
            assert len(params) == 1, "You can only have one parameter for an evaluation function."
            param = params[0].name
            hints = get_type_hints(method)
            param_type = hints[param]
            assert param_type is RuleEvaluationContext, "Input parameter must be `RuleEvaluationContext`"

            # Return type
            assert "return" in hints, f"Evaluator {rule.evaluator_function} does not specify its return type."
            return_type = hints["return"]
            assert return_type is bool, "Return type must be bool"

    def test_unique_ids(self):
        rules: Sequence[Rule] = self.rule_reader.load()
        passed = set()
        for rule in rules:
            assert rule.id not in passed, f"Rule ID '{rule.id}' is used twice"
            passed.add(rule.id)

    def test_rule_parameter_constraints(self):
        rules: Sequence[Rule] = self.rule_reader.load()
        for rule in rules:
            keys = set()
            if rule.with_set_call_parameter:
                keys.update(rule.with_set_call_parameter)
            if rule.without_set_call_parameter:
                keys.update(rule.without_set_call_parameter)
            if rule.with_call_parameter:
                keys.update(rule.with_call_parameter)
            if rule.without_call_parameter:
                keys.update(rule.without_call_parameter)
            if len(keys) == 0:
                continue

            endpoint = rule.get_full_endpoint()
            obj = import_object(endpoint)
            assert isinstance(obj, Callable), f'Target API "{endpoint}" must be callable'
            interface = get_function_interface(obj)
            py_code = f"{endpoint}()"
            ast = astroid.parse(py_code)
            call = ast.body[0].value
            kwargs = extract_call_arguments(call, interface, set_defaults=True)

            for key in keys:
                assert kwargs.has(key), f'Rule {str(rule)} specifies parameter "{key}", which could not be found.'

    def test_rule_constructor_parameter_constraints(self):
        rules: Sequence[Rule] = self.rule_reader.load()
        for rule in rules:
            keys = set()
            if rule.with_set_constructor_parameter:
                keys.update(rule.with_set_constructor_parameter)
            if rule.without_set_constructor_parameter:
                keys.update(rule.without_set_constructor_parameter)
            if rule.with_constructor_parameter:
                keys.update(rule.with_constructor_parameter)
            if rule.without_constructor_parameter:
                keys.update(rule.without_constructor_parameter)
            if len(keys) == 0:
                continue

            constructor = rule.api
            obj = import_object(constructor)
            assert isinstance(obj, Callable), f'Target API "{constructor}" must be callable: {rule}'
            interface = get_function_interface(obj)
            py_code = f"{constructor}()"
            ast = astroid.parse(py_code)
            call = ast.body[0].value
            kwargs = extract_call_arguments(call, interface, set_defaults=True)

            for key in keys:
                assert kwargs.has(
                    key
                ), f'Rule {str(rule)} specifies constructor parameter "{key}", which could not be found.'


class TestRuleLoaderNoDepricated(TestRuleLoader):
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        default_config = DatasetApiConflictCheckerConfig()
        reader = JsonDirectoryReader(
            default_config.rule_definition_path, path_filter=filter_underscored_files, is_nested=True
        )
        self.rule_reader = RuleLoader(reader, load_depricated=False)

    def test_load_rules(self):
        super().test_load_rules()

    def test_rule_evaluator_endpoints(self):
        super().test_load_rules()

    def test_unique_ids(self):
        super().test_load_rules()

    def test_rule_parameter_constraints(self):
        super().test_load_rules()

    def test_rule_constructor_parameter_constraints(self):
        super().test_load_rules()

    def test_no_depricated_loaded(self):
        rules: Sequence[Rule] = self.rule_reader.load()
        assert not any(
            rule.is_depricated for rule in rules
        ), "A depricated rule was loaded while load_depricated is set to False"
