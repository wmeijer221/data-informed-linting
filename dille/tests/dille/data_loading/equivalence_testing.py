from collections.abc import Sequence, Mapping
import json
import os
from pathlib import Path
import shutil

import astroid
import pylint.testutils

from dille.config import get_setting, ConfigKeys, initialize

from dille.tests.resources.resource_management import load_data_based_script


_TMP_PATH = Path(__file__).parent.parent.parent.joinpath(
    "resources").joinpath("tmp")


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


def _move_file_to_tmp(file_path: Path, name_suffix: str) -> Path:
    file_suffix = file_path.suffix
    file_name = file_path.with_suffix("").name
    target_path = _TMP_PATH.joinpath(file_path.name).with_name(
        f"{file_name}{name_suffix}{file_suffix}")
    os.makedirs(target_path.parent, exist_ok=True)
    shutil.move(file_path, target_path)
    return target_path


def _delete_tmp():
    shutil.rmtree(_TMP_PATH)


def _run_case(checker: pylint.testutils.CheckerTestCase, script_name: str, data_names: Sequence[str], config: dict):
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


def _test_warning_output_equivalence(results_for_calculated, results_for_precomputed):
    assert len(results_for_calculated.messages) == len(
        results_for_precomputed.messages)

    for message_calculated, message_precomputed in zip(
        results_for_calculated.messages, results_for_precomputed.messages
    ):
        assert message_calculated.symbol == message_precomputed.symbol


def _test_stored_property_equivalence(precomputed_file_path_of_calculated, precomputed_file_path_of_precomputed):
    with open(precomputed_file_path_of_calculated, "r", encoding="utf-8") as calc_file:
        calc = json.load(calc_file)

    with open(precomputed_file_path_of_precomputed, "r", encoding="utf-8") as prec_file:
        prec = json.load(prec_file)

    def test_equivalence(calc, prec, depth):
        assert type(calc) is type(prec)
        if isinstance(calc, Mapping):
            assert len(calc) == len(prec)
            calc_keys = set(calc.keys())
            prec_keys = set(prec.keys())

            assert len(calc_keys) == len(prec_keys)
            if depth == 2:
                # At depth == 2, we evaluate the property names, which are supposed to be different
                prefix = "precomputed;"
                prefix_length = len(prefix)
                prec_keys = {key[prefix_length:] if key.startswith(prefix) else key
                             for key in prec_keys}
            assert len(calc_keys.difference(prec_keys)) == 0
            for key in calc_keys:
                sub_calc = calc[key]
                the_key = f"precomputed;{key}" if depth == 2 and not key.startswith("guarantee;") else key
                sub_prec = prec[the_key]
                test_equivalence(sub_calc, sub_prec, depth + 1)
        elif isinstance(calc, Sequence) and not isinstance(calc, str):
            assert len(calc) == len(prec)
            for sub_calc, sub_prec in zip(calc, prec):
                test_equivalence(sub_calc, sub_prec, depth + 1)
        else:
            assert calc == prec

    test_equivalence(calc, prec, 0)


def evaluate_equivalence_of_precomputed_and_calculated_cases(
    checker: pylint.testutils.CheckerTestCase, script_name: str, data_names: Sequence[str]
) -> bool:
    """
    Helper method that standardizes the pipeline used to evaluate
    equivalence in terms of outputted lint-rule violations between
    dille using precomputed and calculated properties; i.e., those
    that use real data, and those that only use high-level properties.

    It then tests whether linter output is identical in terms of the
    violated rules, and whether the serialized data trace is identical
    for the calculated the the precomputed instances.
    """

    config_for_calculated = {
        "save_final_data_state": True,
        "data_backend": "rapid_csv",
        "data_state_storage_path": str(_TMP_PATH.joinpath("storage")),
    }
    results_for_calculated = _run_case(
        checker, script_name, data_names, config_for_calculated)

    precomputed_file_path_of_calculated = _get_precomputed_file()
    precomputed_file_path_of_calculated = _move_file_to_tmp(
        precomputed_file_path_of_calculated, name_suffix="_calculated"
    )
    config_for_precomputed = {
        "save_final_data_state": True,
        "data_backend": "precomputed",
        "precomputed_properties_path": str(precomputed_file_path_of_calculated),
        "data_state_storage_path": str(_TMP_PATH.joinpath("storage")),
    }
    results_for_precomputed = _run_case(
        checker, script_name, data_names, config_for_precomputed)

    precomputed_file_path_of_precomputed = _get_precomputed_file()
    precomputed_file_path_of_precomputed = _move_file_to_tmp(
        precomputed_file_path_of_precomputed, name_suffix="_precomputed"
    )

    _test_warning_output_equivalence(
        results_for_calculated, results_for_precomputed)

    _test_stored_property_equivalence(
        precomputed_file_path_of_calculated, precomputed_file_path_of_precomputed)

    # _delete_tmp()
