import astroid

from dille.api import analyze, extract
from dille.exceptions.safe import set_global_run_safe
from dille.ast_transformation.old.transform import preprocess_pycode
from tests.external_script_test.external_script_test_case import only_when_file_exists, SCRIPT_PATH


class TestExternalScript:
    """
    Utility test case that allows you to run the linter with a specific external script.
    If you want to use this, either don't push the changes to this script, or copy it to
    `test_external_script_copy.py`. That file is ignored by the .gitignore.
    """

    @only_when_file_exists
    def test_api_extract(self):
        extract(str(SCRIPT_PATH), verbose=True, export_format="puml")
        pass

    @only_when_file_exists
    def test_api_analyze(self):
        config = {"load_depricated_guarantees": True}
        detected_faults = analyze([str(SCRIPT_PATH)], config=config, dille_only=True, verbose=True)
        print(detected_faults)
        pass

    @only_when_file_exists
    def test_ast_transformation(self):
        # transformer = MLCodeTransformer()
        with open(SCRIPT_PATH) as input_file:
            code = input_file.read()
        transformed = preprocess_pycode(code, SCRIPT_PATH.parent)
        assert isinstance(transformed, str)
        output_file = SCRIPT_PATH.with_name(f"transformed_{SCRIPT_PATH.name}").with_suffix(".py")
        with open(output_file, "w+") as output_file:
            output_file.write(transformed)

        # Parses the transformed file to an astroid AST, as this will crash when there's a syntax error.
        _ = astroid.parse(transformed, module_name="", path=str(output_file), apply_transforms=False)
        pass
