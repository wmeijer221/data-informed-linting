from pathlib import Path
import shutil

import astroid
import pylint.testutils

from dille.config import initialize, get_setting, ConfigKeys
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.rules.properties.property_container_builder import load_from_precomputed

from dille.tests.resources.resource_management import load_data_based_script_as_ast_body, load_data_based_script
from dille.tests.util import visit_nodes


class TestPrecomputedProperties(pylint.testutils.CheckerTestCase):

    CHECKER_CLASS = DatasetApiConflictChecker

    def test_build_property_container(self):
        preloaded_config = {
            "data_backend": "precomputed",
            "precomputed_properties_path": "./dille/tests/resources/precomputed_properties/simple_properties.json",
        }
        initialize(preloaded_config=preloaded_config, force_reload=True)
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)

        property_container = load_from_precomputed(0)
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
        initialize(preloaded_config=preloaded_config, force_reload=True)
        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)

        body = load_data_based_script_as_ast_body(
            "simple_standard_scaler", ["numeric_uniform_dataset"])
        visit_nodes(self.checker, body, max_idx=5)

        svc_call_node = body[6].value
        self.checker.visit_call(svc_call_node)
        assert len(self.checker.messages) == 0

    def test_identical_outputs(self):
        initialize(force_reload=True, preloaded_config={
                   "save_final_data_state": True})

        # NOTE: we clear the directory so we can assume that there is only one output file later.
        self.output_path = Path(get_setting(ConfigKeys.DataStateStoragePath))
        if self.output_path.exists():
            shutil.rmtree(self.output_path)

        super().setup_method()
        self.checker = self.CHECKER_CLASS(self.linter)

        script = load_data_based_script(
            "simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"])
        script2 = load_data_based_script("simple_standard_scaler", [
                                         "numeric_uniform_dataset"])
        script = "\n\n".join([script2, script])

        module = astroid.parse(script)
        self.walk(module)

        self.checker.close()
        output_file = list(self.output_path.iterdir())[0]
