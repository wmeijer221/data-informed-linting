import logging
from pathlib import Path
import os
import shutil

import astroid

from dille.api import analyze, extract
from dille.ast_transformation.old.transform import preprocess_pycode

SCRIPT_PATH = Path(__file__).parent.joinpath("data")
SCRIPT_PATH = SCRIPT_PATH.joinpath("my_test_file.py")
SCRIPT_PATH = SCRIPT_PATH.absolute().resolve()

logger = logging.getLogger(__name__)


def _purge_all_siblings(keep_file: Path):
    folder_path = keep_file.parent

    for name in os.listdir(folder_path):
        path = os.path.join(folder_path, name)
        if os.path.abspath(path) == str(keep_file):
            continue
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def only_when_file_exists(func):
    """
    Wrapper that automatically skips a test when the SCRIPT_PATH does not exist.
    It deletes all files in the target folder if the file exists (i.e., deleting
    stale files). 
    """

    def wrapper(*args, **kwargs):
        if not SCRIPT_PATH.exists() or SCRIPT_PATH.is_dir():
            logger.info("Skipping test because the testing target file does not exist.")
            return
        _purge_all_siblings(SCRIPT_PATH)
        return func(*args, **kwargs)

    return wrapper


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
        tree = astroid.parse(transformed, module_name="", path=str(output_file), apply_transforms=False)
        pass
