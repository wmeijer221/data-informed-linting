from typing import List, Optional, Dict
import os
import tempfile
from pathlib import Path
import logging

from pylint.lint import PyLinter
from pylint.reporters.json_reporter import JSONReporter

from dille import LOG_FORMAT, register
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.config_loading import load_config
from dille.ast_transformation.old.transform import preprocess_pycode

logger = logging.getLogger(__name__)


def analyze(
    paths: List[str],
    dille_only: bool = False,
    verbose: bool = False,
    config: Optional[Dict] = None,
):
    """
    Run the dille linter on the specified files or directories.
    """
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    if verbose:
        logging.basicConfig(level=logging.DEBUG, force=True, format=LOG_FORMAT)
    else:
        logging.basicConfig(level=logging.FATAL, force=True, format=LOG_FORMAT)

    linter = PyLinter()

    # Capture pylint output as a Python list of dictionaries instead of stdout
    reporter = JSONReporter()
    linter.set_reporter(reporter)

    # Load plugins programmatically
    register(linter, preloaded_config=config)

    if dille_only:
        checker_config = load_config(preloaded_config=config)
        # Instantiate checker to get the dynamically generated message prefixes
        checker = DatasetApiConflictChecker(linter=linter, config=checker_config)
        enable_names = list(checker.msgs.keys())

        linter.disable("all")
        for msg_name in enable_names:
            linter.enable(msg_name)

    # Run the linting process over the paths
    with tempfile.TemporaryDirectory() as temp_dir_str:
        transformed_paths = list()
        temp_dir = Path(temp_dir_str)
        for path in paths:
            py_path = Path(path)
            with open(py_path, "r", encoding="utf-8") as py_file:
                py_code = py_file.read()
            try:
                transformed_pycode = preprocess_pycode(py_code, temp_dir, get_trace=False)
            except Exception as ex:
                logger.error(f"AST transformation failed on file {path}: {ex}")
                continue
            assert isinstance(transformed_pycode, str)
            output_py_path = temp_dir.joinpath(py_path.name)
            with open(output_py_path, "w+", encoding="utf-8") as output_py_file:
                output_py_file.write(transformed_pycode)
            transformed_paths.append(str(output_py_path))

        linter.check(transformed_paths)

    # reporter.messages is a list of objects containing details of the faults
    return reporter.messages
