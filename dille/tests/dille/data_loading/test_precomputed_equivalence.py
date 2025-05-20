from pathlib import Path
import shutil
from collections.abc import Sequence, Mapping
import os
import json

import astroid
import pylint.testutils
import pytest
from pylint.testutils.unittest_linter import UnittestLinter

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker, DatasetApiConflictCheckerConfig
from dille.tracing.data_tracing.properties.property_container_builder import PropertyContainerBuilder

from dille.tests.resources.resource_management import (
    load_data_based_script_as_ast_body,
    get_precomputed_path,
    load_data_based_script,
)
from dille.tests.util import visit_nodes


class TestPrecomputedProperties(pylint.testutils.CheckerTestCase):

    CHECKER_CLASS = DatasetApiConflictChecker
    _TMP_PATH = Path(__file__).parent.parent.parent.joinpath("resources").joinpath("tmp")

    def setup_method_with_config(self, config: DatasetApiConflictCheckerConfig):
        self.linter = UnittestLinter()
        self.checker = self.CHECKER_CLASS(self.linter, config=config)
        for key, value in self.CONFIG.items():
            setattr(self.checker.linter.config, key, value)
        self.checker.open()

    def test_build_property_container(self):
        pc_builder = PropertyContainerBuilder(
            data_backend="precomputed", precomputed_path=str(get_precomputed_path("simple_properties"))
        )
        property_container = pc_builder.build_property_container("X", 0)
        assert len(property_container._properties) == 2
        mn = property_container.get_from_terminal("min")
        assert len(mn) == 1
        assert mn[0].value == 0
        mx = property_container.get_from_terminal("max")
        assert len(mx) == 1
        assert mx[0].value == 1

    def test_standard_scaler_precomputed(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""
        body = load_data_based_script_as_ast_body("simple_standard_scaler", ["numeric_uniform_dataset"])
        visit_nodes(self.checker, body, max_idx=5)

        svc_call_node = body[6].value
        self.checker.visit_call(svc_call_node)
        assert len(self.linter.release_messages()) == 0

    def test_identical_outputs(self):
        cases = [
            ("simple_rf", ["numeric_uniform_dataset", "binary_labels"]),
            ("simple_rf", ["numeric_uniform_dataset", "imbalanced_binary_labels"]),
            ("simple_standard_scaler", ["numeric_uniform_dataset"]),
            ("simple_standard_scaler_different_cols", ["numeric_uniform_dataset"]),
            ("simple_svm", ["numeric_unequally_scaled_dataset", "binary_labels"]),
            ("simple_svm", ["numeric_uniform_dataset", "imbalanced_binary_labels"]),
            ("simple_svm_predict", ["numeric_uniform_dataset", "multiclass_labels"]),
        ]

        for script_name, data_names in cases:
            self._evaluate_equivalence_of_precomputed_and_calculated_cases(self, script_name, data_names)

    @pytest.mark.skip(reason="not a test")
    def _delete_storage_directory(self, data_storage_path: Path):
        if data_storage_path.exists():
            shutil.rmtree(data_storage_path)

    @pytest.mark.skip(reason="not a test")
    def _get_precomputed_file(self, data_storage_path: Path):
        # NOTE: Can only assume it's the first one when `_delete_storage_directory`
        # is called before and only one linter is stored to file.
        output_file = Path(list(data_storage_path.iterdir())[0])
        return output_file

    @pytest.mark.skip(reason="not a test")
    def _move_file_to_tmp(self, file_path: Path, name_suffix: str) -> Path:
        file_suffix = file_path.suffix
        file_name = file_path.with_suffix("").name
        target_path = self._TMP_PATH.joinpath(file_path.name).with_name(f"{file_name}{name_suffix}{file_suffix}")
        os.makedirs(target_path.parent, exist_ok=True)
        shutil.move(file_path, target_path)
        return target_path

    @pytest.mark.skip(reason="not a test")
    def _run_case(
        self,
        checker: pylint.testutils.CheckerTestCase,
        script_name: str,
        data_names: Sequence[str],
        data_storage_path: Path,
    ):
        self._delete_storage_directory(data_storage_path)
        script = load_data_based_script(script_name, data_names)
        module = astroid.parse(script)
        checker.walk(module)
        checker_results = checker.checker
        # NOTE: This is an `DatasetApiConflictChecker` object
        checker.checker.close()

        return checker_results

    @pytest.mark.skip(reason="not a test")
    def _test_warning_output_equivalence(self, results_for_calculated, results_for_precomputed):
        calculated_messages = results_for_calculated.linter.release_messages()
        precomputed_messages = results_for_precomputed.linter.release_messages()
        assert len(calculated_messages) == len(
            precomputed_messages
        ), "Precomputed and calculated analyses have a different number of messages"

        # Asserts whether the flags are the same and in the same order.
        for message_calculated, message_precomputed in zip(
            results_for_calculated.linter.release_messages(), results_for_precomputed.linter.release_messages()
        ):
            assert (
                message_calculated.symbol == message_precomputed.symbol
            ), "The triggered flag is not equivalent for precomputed and calculated analyses"

    @pytest.mark.skip(reason="not a test")
    def _test_stored_property_equivalence(
        self, precomputed_file_path_of_calculated, precomputed_file_path_of_precomputed
    ):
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
                    prec_keys = {key[prefix_length:] if key.startswith(prefix) else key for key in prec_keys}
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

    @pytest.mark.skip(reason="not a test")
    def _evaluate_equivalence_of_precomputed_and_calculated_cases(
        self, checker: pylint.testutils.CheckerTestCase, script_name: str, data_names: Sequence[str]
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

        storage_path = self._TMP_PATH.joinpath("storage")

        # Non-precomputed
        config = DatasetApiConflictCheckerConfig(
            data_backend="rapid_csv", store_final_state=True, data_state_storage_path=storage_path
        )
        self.setup_method_with_config(config)
        results_for_calculated = self._run_case(checker, script_name, data_names, config.data_state_storage_path)

        precomputed_file_path_of_calculated = self._get_precomputed_file(config.data_state_storage_path)
        precomputed_file_path_of_calculated = self._move_file_to_tmp(
            precomputed_file_path_of_calculated, name_suffix="_calculated"
        )

        # Precomputed
        config_for_precomputed = DatasetApiConflictCheckerConfig(
            data_backend="precomputed",
            store_final_state=True,
            data_state_storage_path=storage_path,
            precomputed_properties_path=precomputed_file_path_of_calculated,
        )
        self.setup_method_with_config(config_for_precomputed)
        results_for_precomputed = self._run_case(
            checker, script_name, data_names, config_for_precomputed.data_state_storage_path
        )
        precomputed_file_path_of_precomputed = self._get_precomputed_file(config.data_state_storage_path)
        precomputed_file_path_of_precomputed = self._move_file_to_tmp(
            precomputed_file_path_of_precomputed, name_suffix="_precomputed"
        )

        self._test_warning_output_equivalence(results_for_calculated, results_for_precomputed)

        self._test_stored_property_equivalence(
            precomputed_file_path_of_calculated, precomputed_file_path_of_precomputed
        )

        shutil.rmtree(self._TMP_PATH)
