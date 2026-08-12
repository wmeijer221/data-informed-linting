"""Class which test ChainIndexingPandasChecker."""

import inspect
from collections.abc import Callable, Sequence
from typing import get_type_hints

from dille.base.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.guarantees.calculator import GuaranteeCalculationContext
from dille.guarantees.guarantee import Guarantee
from dille.guarantees.loading import GuaranteeLoader
from dille.util.importing.dynamic_imports import import_object
from dille.util.json_directory_reader import JsonDirectoryReader, filter_underscored_files


class TestGuaranteeLoader:
    """Class which test ChainIndexingPandasChecker."""

    def setup_method(self):
        default_config = DatasetApiConflictCheckerConfig()
        reader = JsonDirectoryReader(
            default_config.guarantee_definition_path, path_filter=filter_underscored_files, is_nested=True
        )
        self.guarantee_reader = GuaranteeLoader(reader)

    def test_load_guarantees(self):
        """Test if the ruleset is loaded correctly."""

        contracts = self.guarantee_reader.load_per_api_endpoint()
        assert len(contracts) > 0
        assert isinstance(contracts, dict)
        assert all(isinstance(v, list) for v in contracts.values())
        assert all(isinstance(r, Guarantee) for v in contracts.values() for r in v)

    def test_guarantee_endpoints(self):
        guarantees: Sequence[Guarantee] = self.guarantee_reader.load()
        for guarantee in guarantees:
            if guarantee.calculator is None:
                continue

            # Method is callable
            method = import_object(guarantee.calculator)
            assert isinstance(method, Callable), "The evaluator must be a method"

            # Input parameter
            sig = inspect.signature(method)
            params = list(sig.parameters.values())
            assert len(params) == 1, "You can only have one parameter for an evaluation function."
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

    # def test_non_overlapping_guarantees(self):
    #     # TODO: I've made a start for this, but gave up for now.
    #     # A proper test for overlapping guarantees would be quite useful.

    #     guarantees: Sequence[Guarantee] = self.guarantee_reader.load()

    #     # Essentially, what we're looking for is whether the constraints of any guarantee are a subset of another.
    #     # They cannot be, as it becomes ambiguous which one's relevant.

    #     # What constraints do we have:
    #     # - API endpoint
    #     # - What property they affect
    #     # - Parameter and hyperparameter constraints

    #     def _create_params_from(params) -> set:
    #         """Helper method to deal with the None entries."""
    #         params_ste = set()
    #         if params is not None:
    #             params_ste.update(params)
    #         return params_ste

    #     def _has_param_set_intersection(params: set, other_params):
    #         """Another helper method to deal with None entries."""
    #         if other_params is None:
    #             return True
    #         inter = params.intersection(other_params)
    #         has_inter = len(inter) > 0
    #         return has_inter

    #     # We're searching from the perspective that the current guarantee would be a subset of the other one.
    #     for guarantee in guarantees:
    #         applies_to = set(guarantee.applies_to)
    #         with_set_constructor_parameter = _create_params_from(guarantee.with_set_constructor_parameter)
    #         without_set_constructor_parameter = _create_params_from(guarantee.without_set_constructor_parameter)
    #         with_set_call_parameter = _create_params_from(guarantee.with_set_call_parameter)
    #         without_set_call_parameter = _create_params_from(guarantee.without_set_call_parameter)

    #         matches = [
    #             other_guarantee
    #             for other_guarantee in guarantees
    #             if
    #             # skip the currently evaluated one.
    #             other_guarantee != guarantee
    #             and other_guarantee.api == guarantee.api  # same API
    #             and other_guarantee.endpoint == guarantee.endpoint  # same endpoint
    #             and
    #             # same affected properties
    #             (
    #                 # We both explicitly specify affected properties
    #                 len(applies_to.intersection(other_guarantee.applies_to)) > 0
    #                 or
    #                 # we define affected properties explicitly, but the other doesn't
    #                 (
    #                     "*" in other_guarantee.applies_to
    #                     and (
    #                         other_guarantee.applies_not_to is None
    #                         or len(applies_to.difference(other_guarantee.applies_not_to)) > 0
    #                     )
    #                 )
    #                 or
    #                 # neither of us defines affected properties explicitly
    #                 ("*" in other_guarantee.applies_to and "*" in applies_to)
    #             )
    #             and
    #             # same set parameter constraints
    #             (
    #                 _has_param_set_intersection(
    #                     with_set_constructor_parameter, other_guarantee.with_set_constructor_parameter
    #                 )
    #                 or _has_param_set_intersection(
    #                     without_set_constructor_parameter, other_guarantee.without_set_constructor_parameter
    #                 )
    #                 or _has_param_set_intersection(with_set_call_parameter, other_guarantee.with_set_call_parameter)
    #                 or _has_param_set_intersection(
    #                     without_set_call_parameter, other_guarantee.without_set_call_parameter
    #                 )
    #             )
    #         ]

    #         # assert len(matches) == 0, \
    #         #     f"Found overlapping constraints {str(guarantee)}, and {matches}"
