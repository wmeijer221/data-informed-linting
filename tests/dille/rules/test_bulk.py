import logging
from pathlib import Path

import astroid
import pylint.testutils
import regex as re

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.util.json_directory_reader import DirectoryReader
from dille.exceptions.dille_not_implemented import DilleNotImplementedError

from tests.resources.resource_management import load_data_based_script_as_ast
from tests.util.capture_log_handler import CaptureLogHandler

import logging

logger = logging.getLogger(__name__)


class _BulkExecutor(pylint.testutils.CheckerTestCase):

    CHECKER_CLASS = DatasetApiConflictChecker

    def execute(self) -> None:
        self._collect_test_args()
        self._run_cases()

    def _collect_test_args(self):
        """Scan all functions in this module to collect unique load_data_based_script_as_ast calls."""

        collected_args = set()
        path = Path(r"tests/dille/rules")
        reader = DirectoryReader(path)
        for file_path in reader.load():
            with open(file_path, "r") as py_path:
                py_code = py_path.read()
            tree = astroid.parse(py_code)
            calls = tree.nodes_of_class(astroid.nodes.Call)
            for call in calls:
                if not hasattr(call.func, "name") or call.func.name not in {
                    "load_data_based_script",
                    "load_data_based_script_as_ast",
                    "load_data_based_script_as_ast_body",
                }:
                    continue

                script = call.args[0]
                datasets = call.args[1]

                if (
                    not isinstance(script, astroid.nodes.Const)
                    or not isinstance(datasets, (astroid.nodes.List, astroid.nodes.Tuple))
                    or any(not isinstance(ele, astroid.nodes.Const) for ele in datasets.elts)
                ):
                    continue

                script = script.value
                datasets = tuple(ele.value for ele in datasets.elts)

                collected_args.add((file_path, script, datasets))
        if len(collected_args) == 0:
            raise ValueError("Did not collect any test cases")
        self.collected_args = list(collected_args)
        self.collected_args.sort()
        logger.info(
            f'Loaded {len(self.collected_args)} test cases for bulk execution')

    def _run_cases(self):
        rule_eval_file = "dille.rules.evaluator"
        logger = logging.getLogger(rule_eval_file)

        self.logs = list()
        for _, script, datasets in self.collected_args:
            tracer = CaptureLogHandler(CaptureLogHandler.ALL)
            with tracer.listen(logger):
                super().setup_method()
                tree = load_data_based_script_as_ast(
                    script, list(datasets))
                self.walk(tree)
            self.logs.append(tracer.messages)


class TestBulk:
    """
    This is a catch-all test, testing all scenarios that are tested in other test cases,
    and seeing if the evaluation module logs any errors, expecting there to be none.
    """

    @classmethod
    def setup_class(cls):
        # We execute all of it once, and then let test cases analyze the results.
        cls._bulk_executor = _BulkExecutor()
        cls._bulk_executor.execute()

    def test_no_errors(self):
        """
        This test case runs all of the used script-data set combinations, allowing you to
        run higher-order tests on their outputs (identifying errors and the like).
        """
        not_implemented_pattern = re.compile(
            rf".*{str(DilleNotImplementedError.__qualname__)}.*")
        print(not_implemented_pattern)

        has_error = False
        msg = ""
        for (path, script, datasets), logs in zip(self._bulk_executor.collected_args, self._bulk_executor.logs):
            errors = [log for levelno, log in logs if
                      levelno == logging.ERROR and
                      not not_implemented_pattern.search(log)]
            if len(errors) == 0:
                continue
            has_error = True
            msg += (
                f'Script "{script}" with datasets "{", ".join(datasets)}" from "{str(path)}" '
                + "has failing evaluations {}\n\n".format(
                    ", ".join([f"\n'{error}'" for error in logs]))
            )
        assert not has_error, msg

    def test_number_of_flags(self):
        # This only captures non-depricated logs.
        violation_regex = re.compile(
            r'^Call to "(?P<class_name>[\w\.]+)" violated (?P<rule_count>\d+) rules: (?P<violations>.*)$')
        for i, logs in enumerate(self._bulk_executor.logs):
            logs = [log for levelno, log in logs if
                    levelno == logging.INFO and
                    violation_regex.search(log)]
            logger.info(f"({i}) Found {len(logs)} violations.")

        pass
