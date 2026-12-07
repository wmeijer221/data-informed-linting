import logging
import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set, Tuple

from pylint.lint import PyLinter
from pylint.message import Message
from pylint.reporters.json_reporter import JSONReporter

from dille import LOG_FORMAT
from dille.ast_transformation.transform import preprocess_pyfile
from dille.base.config_loading import load_config
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.exceptions.decorator import raise_as_dille_exception
from dille.exceptions.dille_exception import DilleException
from dille.extract_pipeline.pipeline_exporter import export_pipeline
from dille.util.dille_file_names import dille_file_name
from dille.util.virtual_file import virtual_tmp_dir

logger = logging.getLogger(__name__)

_ANALYSIS_DIRECTORY_NAME = "analysis"


@raise_as_dille_exception
def analyze(
    paths: List[str],
    dille_only: bool = False,
    verbose: bool = False,
    config: Optional[Dict] = None,
) -> List[Message]:
    """
    Run the dille linter on the specified Python files.
    """
    _assert_paths_exist(paths)
    _configure_logger(verbose)
    linter, reporter = _register_linter(config, dille_only)
    trans_to_input_py_path_mapping = _do_analysis(linter, paths)
    messages = reporter.messages
    dille_msg_ids = set(_get_dille_checker(linter).msgs.keys())
    _restore_original_paths(messages, trans_to_input_py_path_mapping, dille_msg_ids)
    return messages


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
    # HACK: W5201 is a stub rule; this must be enabled, as otherwise
    # the checker is disabled altogether, meaning the data (etc.)
    # tracers don't update.
    linter.enable("W5201")
    _do_analysis(linter, paths)
    # TODO: The exported pipelines refer to locations in the transformed code rather than the original file (#88).
    my_checker = _get_dille_checker(linter)
    input_py_path = Path(path)
    input_py_name = dille_file_name(f"export_{input_py_path.stem}.{export_format}")
    output_path = input_py_path.with_name(input_py_name)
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


def _do_analysis(linter: PyLinter, paths: List[str]) -> Dict[str, str]:
    """
    Analyzes the files at the given paths. The files are transformed first, and the transformed copies are
    analyzed; their source maps allow the analysis to report findings at their location in the original files.
    Returns a mapping from the paths of the transformed copies to the paths of their original files.
    """
    trans_to_input_py_path_mapping = dict()
    with virtual_tmp_dir(name=_ANALYSIS_DIRECTORY_NAME) as temp_dir_str:
        temp_dir = Path(temp_dir_str)
        for index, input_path in enumerate(paths):
            input_py_path = Path(input_path)
            # Each file gets its own directory, so files with the same name (and their auxiliary files) don't collide.
            file_name = dille_file_name(f"transformed_{input_py_path.name}")
            trans_py_path = temp_dir.joinpath(str(index), file_name)
            trans_py_path.parent.mkdir()
            # TODO: A failed transformation leaves no output file, which Pylint reports as a missing file (F0001) (#89).
            preprocess_pyfile(input_py_path, output_path=trans_py_path)
            trans_to_input_py_path_mapping[str(trans_py_path)] = input_path
        linter.check(list(trans_to_input_py_path_mapping.keys()))
    return trans_to_input_py_path_mapping


def _get_dille_checker(linter: PyLinter) -> DatasetApiConflictChecker:
    my_checkers = [checker for checker in linter.get_checkers() if isinstance(checker, DatasetApiConflictChecker)]
    if len(my_checkers) != 1:
        raise DilleException(f"Expected exactly one checker of type `DatasetApiConflictChecker`, but found {len(my_checkers)}.")
    my_checker = my_checkers[0]
    return my_checker


def _restore_original_paths(
    messages: List[Message], trans_to_input_py_path_mapping: Dict[str, str], dille_msg_ids: Set[str]
) -> None:
    """
    Updates dille's messages about the transformed copies of files to refer to the original files instead,
    as dille reports them at their location in the original files. Messages of pylint's own checkers refer
    to locations in the transformed copies, so they are left as is.
    """
    for message in messages:
        if message.msg_id not in dille_msg_ids:
            continue
        original_path = trans_to_input_py_path_mapping.get(message.abspath)
        if original_path is None:
            original_path = trans_to_input_py_path_mapping.get(message.path)
        if original_path is None:
            # The message is not about one of the transformed copies.
            continue
        message.path = original_path
        message.abspath = os.path.abspath(original_path)
