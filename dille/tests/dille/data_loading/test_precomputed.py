import importlib
import pylint.testutils

import dille.config
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.rules.properties.property_container_builder import load_from_precomputed

from dille.tests.resources.resource_management import load_data_based_script_as_ast_body
from dille.tests.util import visit_nodes
from dille.tests.dille.data_loading.equivalence_testing import evaluate_equivalence_of_precomputed_and_calculated_cases


class TestPrecomputedProperties(pylint.testutils.CheckerTestCase):

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_build_property_container(self):
        preloaded_config = {
            "data_backend": "precomputed",
            "precomputed_properties_path": "./dille/tests/resources/precomputed_properties/simple_properties.json",
        }
        # TODO: Rework the config system such that it doesn't require reloading to ensure isolation across threads.
        # Quite a lot of the test cases have this boilerplate code now, which is suboptimal.
        importlib.reload(dille.config)
        dille.config.initialize(preloaded_config=preloaded_config, force_reload=True)
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)

        property_container = load_from_precomputed("X", 0)
        assert len(property_container._properties) == 2
        mn = property_container.get_from_terminal("min")
        assert len(mn) == 1
        assert mn[0].value == 0
        mx = property_container.get_from_terminal("max")
        assert len(mx) == 1
        assert mx[0].value == 1


    def test_standard_scaler_precomputed(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""
        preloaded_config = {
            "data_backend": "precomputed",
            "precomputed_properties_path": "./dille/tests/resources/precomputed_properties/simple_standard_scaler_properties.json",
        }
        importlib.reload(dille.config)
        dille.config.initialize(preloaded_config=preloaded_config, force_reload=True)
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)

        body = load_data_based_script_as_ast_body(
            "simple_standard_scaler", ["numeric_uniform_dataset"])
        visit_nodes(self.checker, body, max_idx=5)

        svc_call_node = body[6].value
        self.checker.visit_call(svc_call_node)
        assert len(self.checker.messages) == 0


    def test_identical_outputs(self):
        cases = [
            ("simple_rf", ["numeric_uniform_dataset", "binary_labels"]),
            ("simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"]),
            ("simple_standard_scaler", ["numeric_uniform_dataset"]),
            ("simple_standard_scaler_different_cols", ["numeric_uniform_dataset"]),
            ("simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"]),
            ("simple_svm", ["numeric_uniform_dataset", "imbalanced_binary_labels"]),
            ("simple_svm_predict", ["numeric_uniform_dataset", "multiclass_labels"])
        ]

        for script_name, data_names in cases:
            evaluate_equivalence_of_precomputed_and_calculated_cases(
                self, script_name, data_names)
