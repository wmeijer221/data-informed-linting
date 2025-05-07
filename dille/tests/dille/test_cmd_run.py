import sys
import os
import subprocess
from dille.dataset_api_conflict_checker import DatasetApiConflictChecker, MSG_KEY

from dille.tests.resources.resource_management import load_data_based_script
from dille.tests.util import run_all_assignments


from pathlib import Path


class TestSklearnRandomForest:
    def test_cmd_run(self):
        script = load_data_based_script("simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"])
        output_path = Path("dille/tests/resources").joinpath("tmp").joinpath("script.py").absolute()
        if not output_path.parent.exists():
            os.makedirs(output_path.parent, exist_ok=True)
        with open(output_path, "w+", encoding="utf-8") as output_file:
            output_file.write(script)

        cmd = [
            sys.executable,
            "-m",
            "pylint",
            "--load-plugins",
            "dille",
            "--disable=all",
            "--enable=data-api-conflict",
            str(output_path),
        ]
        print(cmd)
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        stdout = result.stdout
        stderr = result.stderr
        print(result.returncode)
        os.remove(output_path)
        assert MSG_KEY in stdout
