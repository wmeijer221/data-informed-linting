from pathlib import Path
from collections.abc import Mapping, Sequence
import astroid

import logging

logger = logging.getLogger(__name__)

BASE_PATH = Path(__file__).parent.joinpath("resources").absolute()
DATA_BASE_PATH = BASE_PATH.joinpath("data")
SCRIPTS_BASE_PATH = BASE_PATH.joinpath("scripts")

logger.info('Loading test resources from "%s"', BASE_PATH)


# TODO: Should we implement this as a decorator instead?
def load_data_based_script(script_path: Path, data_paths: Sequence[Path] | Mapping[str, Path]) -> str:
    """Loads a script that uses data where the data paths are configurable."""

    script_path = SCRIPTS_BASE_PATH.joinpath(script_path)
    assert script_path.exists(), f"Script path '{script_path}' does not exist."

    if isinstance(data_paths, Sequence):
        data_paths = {f"data_path_{i}": path for i, path in enumerate(data_paths)}
    data_paths = {key: DATA_BASE_PATH.joinpath(path) for key, path in data_paths.items()}

    for path in data_paths.values():
        assert path.exists(), f"Data path '{path}' does not exist."

    with open(script_path, "r", encoding="utf-8") as script_file:
        script = script_file.read()
    formatted_script = script.format(**data_paths)

    return formatted_script


def load_data_based_script_as_ast_body(
    script_path: Path, data_paths: Sequence[Path] | Mapping[str, Path]
) -> Sequence[astroid.NodeNG]:
    """Loads a script that uses data where the data paths are configurable and returns it as an AST."""
    script = load_data_based_script(script_path, data_paths)
    body = astroid.parse(script).body
    return body


def run_all_assignments(checker, nodes: Sequence[astroid.NodeNG]):
    # TODO: This does not support anything beyond a regular assignment.
    for node in nodes:
        if isinstance(node, astroid.Assign):
            checker.visit_assign(node)
