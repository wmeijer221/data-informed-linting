import json
import tempfile
from pathlib import Path

from dille.base.dataset_api_conflict_checker import DatasetApiConflictCheckerConfig
from dille.extract_pipeline.pipeline_exporter import PipelineExporter
from tests.resources.resource_management import load_data_based_script
from tests.util.checker_test_case_with_args import DilleCheckerTestCase

TEST_EXPORT_FOLDER = "./tmp/"

if not Path(TEST_EXPORT_FOLDER).exists():
    import os

    os.makedirs(Path(TEST_EXPORT_FOLDER).absolute().resolve())


class TestPipelineExport(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_KWARGS = {"config": DatasetApiConflictCheckerConfig()}

    def setup_method(self):
        super().setup_method()
        self.linter.disable("all")

    def test_export_pipeline_to_puml(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        _ = self.walk_script(script)

        exporter = PipelineExporter(self.checker)
        with tempfile.NamedTemporaryFile(dir=TEST_EXPORT_FOLDER, suffix=".puml") as tmp_file:
            exporter.export(Path(tmp_file.name))

            _ = tmp_file.read()
            # TODO: Add a proper test here.

    def test_export_pipeline_to_json(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""

        script = load_data_based_script("simple_standard_scaler", ["numeric_uniform_dataset"])
        self.walk_script(script)

        exporter = PipelineExporter(self.checker, export_format="json")
        with tempfile.NamedTemporaryFile(dir=TEST_EXPORT_FOLDER, suffix=".json") as tmp_file:
            exporter.export(Path(tmp_file.name))
            exported = tmp_file.read()

        pipeline = json.loads(exported)
        assert len(pipeline) > 0, "Pipeline cannot be empty."
        assert any(
            len(node["references"]) > 0 if "references" in node else False for node in pipeline.values()
        ), "Expected at least one node to have parents."

        # TODO: Add more proper tests here.
