from collections.abc import Set
from pathlib import Path
from typing import Tuple

import astroid
import astroid.nodes as nodes
import pytest
from pylint.testutils.output_line import MessageTest

from dille.base.dataset_api_conflict_checker_config import DatasetApiConflictCheckerConfig
from dille.util.json_directory_reader import DirectoryReader
from tests.resources.resource_management import DEFAULT_GENERATED_DATASET_DIRECTORY, load_data_based_script
from tests.util.checker_test_case_with_args import DilleCheckerTestCase
from tests.util.dille_output_definition_ids import get_pattern_for_definition

GLOBAL_PRECOMPUTE_FILE_PATH = (
    Path(DEFAULT_GENERATED_DATASET_DIRECTORY).joinpath("precomputed").joinpath("precomputed_properties.parquet")
)

NO_HIGH_CORRELATION_NAME = get_pattern_for_definition("No High Correlation")

SAMPLED_GLOBAL_CONFIG = DatasetApiConflictCheckerConfig(
    data_backend="sampled_dataset",
    create_precomputed_files_on_close=True,
    global_precomputed_output_file_path=GLOBAL_PRECOMPUTE_FILE_PATH,
    global_precomputed_input_file_path=GLOBAL_PRECOMPUTE_FILE_PATH,
    load_depricated_guarantees=True,
    load_depricated_rules=True,
)

PRECOMP_GLOBAL_CONFIG = DatasetApiConflictCheckerConfig(
    data_backend="precomputed",
    create_precomputed_files_on_close=False,
    global_precomputed_output_file_path=GLOBAL_PRECOMPUTE_FILE_PATH,
    global_precomputed_input_file_path=GLOBAL_PRECOMPUTE_FILE_PATH,
    load_depricated_guarantees=True,
    load_depricated_rules=True,
)


SAMPLED_LOCAL_CONFIG = DatasetApiConflictCheckerConfig(
    data_backend="sampled_dataset",
    create_precomputed_files_on_close=True,
    global_precomputed_output_file_path=None,
    global_precomputed_input_file_path=None,
    load_depricated_guarantees=True,
    load_depricated_rules=True,
)

PRECOMP_LOCAL_CONFIG = DatasetApiConflictCheckerConfig(
    data_backend="precomputed",
    create_precomputed_files_on_close=False,
    global_precomputed_output_file_path=None,
    global_precomputed_input_file_path=None,
    load_depricated_guarantees=True,
    load_depricated_rules=True,
)


class TestPrecomputedWritingAndLoading(DilleCheckerTestCase):
    """Class which test ChainIndexingPandasChecker."""

    CHECKER_KWARGS = {"config": SAMPLED_GLOBAL_CONFIG}

    def setup_method(self):
        self._collected_args: Set[Tuple[str, str, Tuple[str, ...]]] = set()
        self._collect_test_args()
        super().setup_method()

    def _collect_test_args(self):
        # TODO: This code is duplicated from `test_rule_errors`
        """Scan all functions in this module to collect unique load_data_based_script_as_ast calls."""

        path = Path(r"tests/dille/rules/test_individual_rules")
        reader = DirectoryReader(path)
        for file_path in reader.load():
            with open(file_path, "r") as py_path:
                py_code = py_path.read()
            tree = astroid.parse(py_code)
            calls = tree.nodes_of_class(nodes.Call)
            for call in calls:
                if not hasattr(call.func, "name") or getattr(call.func, "name") not in {
                    "load_data_based_script",
                    "load_data_based_script_as_ast",
                    "load_data_based_script_as_ast_body",
                }:
                    continue

                script = call.args[0]
                datasets = call.args[1]

                if (
                    not isinstance(script, nodes.Const)
                    or not isinstance(datasets, (nodes.List, nodes.Tuple))
                    or any(not isinstance(ele, nodes.Const) for ele in datasets.elts)
                ):
                    continue

                script = script.value
                datasets = tuple(ele.value for ele in datasets.elts)

                self._collected_args.add((file_path, script, datasets))
        assert len(self._collected_args) > 0, "Did not collect any test cases"

    @pytest.mark.order("last")
    def test_equivalent_flags_real_data_and_global_precomputed(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""
        for _, script, datasets in self._collected_args:
            self._evaluate_results_of_one_experiment(script, list(datasets), SAMPLED_GLOBAL_CONFIG, PRECOMP_GLOBAL_CONFIG)

    @pytest.mark.order("last")
    def test_equivalent_flags_real_data_and_local_precomputed(self):
        """Message should be added if there is a chain indexing on pandas dataframe."""
        for _, script, datasets in self._collected_args:
            self._evaluate_results_of_one_experiment(script, list(datasets), SAMPLED_LOCAL_CONFIG, PRECOMP_LOCAL_CONFIG)

    def _evaluate_results_of_one_experiment(
        self, script_name: str, dataset_names: list[str], sampled_config: dict, precomp_config: dict
    ):
        # Setup step to have real properties.
        first_messages = self._run_with_config(script_name, dataset_names, sampled_config)

        # Setup step to have precomputed properties.
        second_messages = self._run_with_config(script_name, dataset_names, precomp_config)

        assert len(first_messages) == len(
            second_messages
        ), f"The number of returned messages is different. Expected {first_messages}, received {second_messages}"
        assert all(
            any(self._are_similar_messages(message_a, message_b) for message_a in first_messages)
            for message_b in second_messages
        ), f"Could not match all messages. Expected {first_messages}, received {second_messages}"

    def _are_similar_messages(self, message_a: MessageTest, message_b: MessageTest) -> bool:
        keys = ["msg_id", "line", "end_line", "col_offset", "end_col_offset"]
        for key in keys:
            if getattr(message_a, key) != getattr(message_b, key):
                return False
        return True

    def _run_with_config(self, script_name: str, dataset_names: list[str], config: DatasetApiConflictCheckerConfig):
        self.CHECKER_KWARGS["config"] = config
        self.setup_method()
        source = load_data_based_script(script_name, dataset_names)
        _ = self.walk_script(source)
        messages = self.linter.release_messages()
        self.checker.close()
        return messages
