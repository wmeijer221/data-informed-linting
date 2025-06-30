"""Class which test ChainIndexingPandasChecker."""

from collections.abc import Sequence, Callable
import inspect
from typing import get_type_hints

from dille.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.loading import GuaranteeLoader
from dille.guarantees.guarantee import Guarantee
from dille.util.dynamic_imports import import_object
from dille.util.json_directory_reader import JsonDirectoryReader, filter_underscored_files


class TestGuaranteeLoader:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        default_config = DatasetApiConflictCheckerConfig()
        reader = JsonDirectoryReader(
            default_config.guarantee_definition_path, path_filter=filter_underscored_files, is_nested=True)
        self.guarantee_reader = GuaranteeLoader(reader)

    def test_load_guarantees(self):
        """Test if the ruleset is loaded correctly."""

        contracts = self.guarantee_reader.load_per_api_endpoint()
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Guarantee)
                   for v in contracts.values() for r in v)

    def test_guarantee_endpoints(self):
        guarantees: Sequence[Guarantee] = self.guarantee_reader.load()
        for guarantee in guarantees:
            if guarantee.calculator is None:
                continue

            # Method is callable
            method = import_object(guarantee.calculator)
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
            assert param_type is GuaranteeCalculationContext, "Input parameter must be `RuleEvaluationContext`"

    def test_unique_ids(self):
        guarantees: Sequence[Guarantee] = self.guarantee_reader.load()
        passed = set()
        for guarantee in guarantees:
            assert guarantee.id not in passed, f"Rule ID '{guarantee.id}' is used twice"
            passed.add(guarantee.id)
