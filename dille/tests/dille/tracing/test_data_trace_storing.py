"""Class which test ChainIndexingPandasChecker."""

import astroid
from collections.abc import Mapping, Sequence
import importlib
import json
from pathlib import Path
import pylint.testutils
import shutil

import dille.config
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from dille.tests.resources.resource_management import load_data_based_script

# TODO: Add more tests to make sure ALL properties we can calculate are serialized at least once.


class TestTDataTraceStoring(pylint.testutils.CheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        
        importlib.reload(dille.config)

        dille.config.initialize(force_reload=True, preloaded_config={
                   "save_final_data_state": True})

        # NOTE: we clear the directory so we can assume that there is only one output file later.
        self.output_path = Path(dille.config.get_setting(dille.config.ConfigKeys.DataStateStoragePath))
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

    def test_output_file_exists(self):
        assert self.output_path.is_dir()
        files = list(self.output_path.iterdir())
        assert len(files) == 1
        output_file = files[0]
        assert output_file.is_file()


    def test_output_format(self):
        output_file = list(self.output_path.iterdir())[0]
        with open(output_file, "r", encoding="utf-8") as json_file:
            j_data = json.load(json_file)
        assert isinstance(j_data, dict)
        keys = set(j_data.keys())
        expected_keys = ["df", "X", "df_labels", "y"]
        assert len(keys) == len(expected_keys)
        assert len(keys.difference(expected_keys)) == 0

        for _, timed_properties in j_data.items():
            assert isinstance(timed_properties, dict)

            for timestamp, properties in timed_properties.items():
                assert int(timestamp) >= 0
                assert isinstance(properties, dict)

                for _, prop in properties.items():
                    assert isinstance(
                        prop, (int, float, str, bool, bytes, type(None), Mapping, Sequence))
