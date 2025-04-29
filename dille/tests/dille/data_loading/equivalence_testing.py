from collections.abc import Sequence
import os
from pathlib import Path
import shutil

import astroid
import pylint.testutils

from dille.config import get_setting, ConfigKeys, initialize

from dille.tests.resources.resource_management import load_data_based_script


def _delete_storage_directory():
    output_path = Path(get_setting(ConfigKeys.DataStateStoragePath))
    if output_path.exists():
        shutil.rmtree(output_path)


def _get_precomputed_file():
    output_path = Path(get_setting(ConfigKeys.DataStateStoragePath))
    # NOTE: Can only assume it's the first one when `_delete_storage_directory`
    # is called before and only one linter is stored to file.
    output_file = Path(list(output_path.iterdir())[0])
    return output_file


def _move_file_to_tmp(file_name: Path, name_suffix: str) -> Path:
    target_path = Path(__file__).parent.parent.parent\
        .joinpath("resources")\
        .joinpath('tmp')\
        .joinpath(file_name.name).with_name(f"{file_name.name}{name_suffix}")
    os.makedirs(target_path.parent, exist_ok=True)
    shutil.move(file_name, target_path)
    return target_path


def _run_case(
    checker: pylint.testutils.CheckerTestCase,
    script_name: str,
    data_names: Sequence[str],
    config: dict
):
    _delete_storage_directory()

    initialize(preloaded_config=config, force_reload=True)

    # Sets up checker.
    checker.setup_method()
    checker.checker = checker.CHECKER_CLASS(checker.linter)

    script = load_data_based_script(script_name, data_names)
    module = astroid.parse(script)
    checker.walk(module)
    checker_results = checker.checker
    # NOTE: This is an `DatasetApiConflictChecker` object
    checker.checker.close()

    return checker_results


def evaluate_equivalence_of_precomputed_and_calculated_cases(
        checker: pylint.testutils.CheckerTestCase,
        script_name: str,
        data_names: Sequence[str]
) -> bool:
    """
    Helper method that standardizes the pipeline used to evaluate
    equivalence in terms of outputted lint-rule violations between
    dille using precomputed and calculated properties; i.e., those
    that use real data, and those that only use high-level properties.
    """

    config_for_calculated = {
        'save_final_data_state': True,
        "data_backend": "rapid_csv"
    }
    results_for_calculated = _run_case(
        checker, script_name, data_names, config_for_calculated)

    precomputed_file_path_of_calculated = _get_precomputed_file()
    precomputed_file_path_of_calculated = _move_file_to_tmp(
        precomputed_file_path_of_calculated, name_suffix='_calculated')
    config_for_precomputed = {
        'save_final_data_state': True,
        "data_backend": "precomputed",
        "precomputed_properties_path": str(precomputed_file_path_of_calculated)
    }
    results_for_precomputed = _run_case(
        checker, script_name, data_names, config_for_precomputed)

    precomputed_file_path_of_precomputed = _get_precomputed_file()
    precomputed_file_path_of_precomputed = _move_file_to_tmp(
        precomputed_file_path_of_precomputed, name_suffix='_precomputed')

    assert len(results_for_calculated.messages) == len(
        results_for_precomputed.messages)

    for message_calculated, message_precomputed in zip(results_for_calculated.messages, results_for_precomputed.messages):
        assert message_calculated.symbol == message_precomputed.symbol
