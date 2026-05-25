import astroid
from pathlib import Path

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker, DatasetApiConflictCheckerConfig
from dille.api import analyze

from tests.util.checker_test_case_with_args import CheckerTestCaseWithArgs

SCRIPT = """
"""

SCRIPT_PATH = Path(__file__).parent.joinpath("files")
SCRIPT_PATH = SCRIPT_PATH.joinpath('.')

class TestExternalScript(CheckerTestCaseWithArgs):
    """
    Utility test case that allows you to run the linter with a specific external script.
    If you want to use this, either don't push the changes to this script, or copy it to
    `test_external_script_copy.py`. That file is ignored by the .gitignore.
    """

    CHECKER_CLASS = DatasetApiConflictChecker
    CHECKER_KWARGS = {
        "config": DatasetApiConflictCheckerConfig(
            data_backend="complete_dataset",
            create_precomputed_files_on_close=True,
            global_precomputed_output_file_path=None,
            load_depricated_guarantees=False,
        )
    }

    def test_extenal_script(self):
        body = astroid.parse(SCRIPT)
        self.walk(body)

    def test_external_script(self):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            return
        detected_faults = analyze([str(SCRIPT_PATH)], dille_only=True, verbose=True)
        print(detected_faults)
        assert len(detected_faults) > 0

        