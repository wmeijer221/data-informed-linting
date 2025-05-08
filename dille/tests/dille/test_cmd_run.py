import sys
import os
import subprocess
import regex as re

from dille.tests.resources.resource_management import load_data_based_script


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
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        os.remove(output_path)

        assert result.returncode < 32, "Pylint process terminated with 'Usage error' flag."

        expr = re.compile(r"dille-[a-z]{5}\d{3}(?:-[a-z]+)+")
        res = re.findall(expr, result.stdout)
        assert len(res) > 0, "There must be at least one violated rule."
