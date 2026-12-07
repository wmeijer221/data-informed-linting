import logging

import astroid

from dille.api import analyze, extract
from dille.ast_transformation.transform import preprocess_pycode

# from dille.exceptions.safe import set_global_run_safe
from tests.external_script_test.external_script_test_case import SCRIPT_PATH, external_file_exists

logging.basicConfig(level=logging.DEBUG)


class TestExternalScript:
    """
    Utility test case that allows you to run the linter with a specific external script.
    If you want to use this, either don't push the changes to this script, or copy it to
    `test_external_script_copy.py`. That file is ignored by the .gitignore.
    """

    # def setup_method(self):
    #     set_global_run_safe(run_safe=False)

    def test_api_extract_puml(self):
        if external_file_exists():
            extract(str(SCRIPT_PATH), verbose=True, export_format="puml")
            pass

    def test_api_extract_html(self):
        if external_file_exists():
            extract(str(SCRIPT_PATH), verbose=True, export_format="html")
            pass

    def test_api_analyze(self):
        if external_file_exists():
            detected_faults = analyze([str(SCRIPT_PATH)], verbose=True)
            print(detected_faults)
            pass

    def test_ast_transformation(self):
        if external_file_exists():
            with open(SCRIPT_PATH) as input_file:
                code = input_file.read()
            transformed, _ = preprocess_pycode(code, SCRIPT_PATH.parent)
            assert isinstance(transformed, str)
            output_file = SCRIPT_PATH.with_name(f"transformed_{SCRIPT_PATH.name}").with_suffix(".py")
            with open(output_file, "w+") as output_file:
                output_file.write(transformed)

            # Parses the transformed file to an astroid AST, as this will crash when there's a syntax error.
            _ = astroid.parse(transformed, module_name="", path=str(output_file), apply_transforms=False)
            pass
