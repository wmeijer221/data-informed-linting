import logging
import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from pylint.lint import PyLinter
from pylint.message import Message
from pylint.reporters.json_reporter import JSONReporter

from dille import LOG_FORMAT
from dille.ast_transformation.old.transform import preprocess_pycode
from dille.base.config_loading import load_config
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.exceptions.decorator import raise_as_dille_exception
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.pipeline_exporter import export_pipeline
from dille.util.virtual_file import virtual_tmp_dir

logger = logging.getLogger(__name__)


@raise_as_dille_exception
def analyze(
    paths: List[str],
    dille_only: bool = False,
    verbose: bool = False,
    config: Optional[Dict] = None,
) -> List[Message]:
    """
    Run the dille linter on the specified files or directories.
    """
    _assert_paths_exist(paths)
    _configure_logger(verbose)
    linter, reporter = _register_linter(config, dille_only)
    _do_analysis(linter, paths)
    # TODO: Currently, figuring out where your local precomputed
    # files are is a bit of a mess as they could literally be anywhere.
    # We should probably output these in some manner.
    return reporter.messages


@raise_as_dille_exception
def extract(path: str, export_format: Literal["json", "puml", "html"], verbose: bool = False):
    """
    Run the dille linter on the specified files or directories.
    """
    paths = [path]
    _assert_paths_exist(paths)
    _configure_logger(verbose)
    # We can use default settings without emphasis on dille rules,
    # as we disable all rules anyway.
    linter, _ = _register_linter(config=None, dille_only=False)
    linter.disable("all")
    # W5201 is a stub rule; this must be enabled, as otherwise
    # the checker is disabled altogether, meaning the data (etc.)
    # tracers don't update.
    linter.enable("W5201")
    _do_analysis(linter, paths)
    my_checkers = [checker for checker in linter.get_checkers() if isinstance(checker, DatasetApiConflictChecker)]
    if len(my_checkers) != 1:
        raise DilleException(f"Expected exactly one checker of type `DatasetApiConflictChecker`, but found {len(my_checkers)}.")
    my_checker = my_checkers[0]
    output_path = Path(path).with_suffix(f".export.{export_format}")
    export_pipeline(my_checker, output_path, export_format=export_format)
    return str(output_path)


def _assert_paths_exist(paths: List[str]):
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(path)


def _configure_logger(verbose: bool):
    if verbose:
        logging.basicConfig(level=logging.DEBUG, force=True, format=LOG_FORMAT)
    else:
        logging.basicConfig(level=logging.FATAL, force=True, format=LOG_FORMAT)


def _register_linter(config: Optional[dict], dille_only: bool) -> Tuple[PyLinter, JSONReporter]:
    linter = PyLinter()

    # Capture pylint output as a Python list of dictionaries instead of stdout
    reporter = JSONReporter()
    linter.set_reporter(reporter)

    checker_config = load_config(preloaded_config=config)
    checker = DatasetApiConflictChecker(linter=linter, config=checker_config)
    linter.register_checker(checker)

    if dille_only:
        # The checker's message IDs are generated dynamically from the loaded config.
        linter.disable("all")
        for msg_name in checker.msgs.keys():
            linter.enable(msg_name)

    return linter, reporter


def _do_analysis(linter, paths):
    # TODO: Pylint analyzes the transformed copies written to the temporary directory, so reported
    # messages refer to those copies: `Message.path` points to a temporary file that is deleted when
    # this function returns, and line/column numbers refer to the transformed source (which shifts lines,
    # e.g., when call arguments are extracted into separate assignments). The trace that could map nodes
    # back to the original source is discarded (`get_trace=False` below). See the corresponding TODO in
    # `DatasetApiConflictChecker._report_failed_rule`.
    # Run the linting process over the paths
    with virtual_tmp_dir() as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        transformed_paths = list()
        for path in paths:
            py_path = Path(path)
            with open(py_path, "r", encoding="utf-8") as py_file:
                py_code = py_file.read()
            transformed_pycode = preprocess_pycode(py_code, temp_dir, get_trace=False)
            if transformed_pycode is None:
                raise ValueError("Preprocessing returned no source code.")
            if not isinstance(transformed_pycode, str):
                raise TypeError(f"Expected str, received {type(transformed_pycode)}")
            output_py_path = temp_dir.joinpath(py_path.name)
            with open(output_py_path, "w+", encoding="utf-8") as output_py_file:
                output_py_file.write(transformed_pycode)
            transformed_paths.append(str(output_py_path))
        linter.check(transformed_paths)
