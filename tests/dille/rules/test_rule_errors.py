from contextlib import contextmanager
import logging
from typing import Set, Tuple

import pylint.testutils

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

from tests.resources.resource_management import load_data_based_script_as_ast

from pathlib import Path
from dille.util.json_directory_reader import DirectoryReader
import astroid


class TestErrorOutput(pylint.testutils.CheckerTestCase):
    """
    This is a catch-all test, testing all scenarios that are tested in other test cases,
    and seeing if the evaluation module logs any errors, expecting there to be none.
    """

    CHECKER_CLASS = DatasetApiConflictChecker

    def setup_method(self):
        self._collected_args: Set[Tuple[str, Tuple[str, ...]]] = set()
        self._collect_test_args()

    def _collect_test_args(self):
        """Scan all functions in this module to collect unique load_data_based_script_as_ast calls."""

        path = Path(r"tests/dille/rules")
        reader = DirectoryReader(path)
        for file_path in reader.load():
            with open(file_path, "r") as py_path:
                py_code = py_path.read()
            tree = astroid.parse(py_code)
            calls = tree.nodes_of_class(astroid.Call)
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
                    not isinstance(script, astroid.Const)
                    or not isinstance(datasets, (astroid.List, astroid.Tuple))
                    or any(not isinstance(ele, astroid.Const) for ele in datasets.elts)
                ):
                    continue

                script = script.value
                datasets = tuple(ele.value for ele in datasets.elts)

                self._collected_args.add((file_path, script, datasets))
        assert len(self._collected_args) > 0, "Did not collect any test cases"
        

    def test_no_errors_in_rule_evaluation(self):
        rule_eval_file = "dille.rules.evaluator"
        logger = logging.getLogger(rule_eval_file)

        results = list()
        for _, script, datasets in self._collected_args:
            tracer = CaptureErrorHandler()
            with tracer.listen(logger):
                super().setup_method()
                tree = load_data_based_script_as_ast(script, list(datasets))
                self.walk(tree)
            results.append(tracer.messages)

        has_error = False
        msg = ""
        for (path, script, datasets), errors in zip(self._collected_args, results):
            if len(errors) == 0:
                continue
            has_error = True
            msg += (
                f'Script "{script}" with datasets "{", ".join(datasets)}" from "{str(path)}" '
                + "has failing evaluations {}\n\n".format(", ".join([f"\n'{error}'" for error in errors]))
            )
        assert not has_error, msg


class CaptureErrorHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        if record.levelno == logging.ERROR:
            msg = self.format(record)
            if "Not Implemented" not in msg:
                self.messages.append(msg)

    @contextmanager
    def listen(self, logger):
        logger.addHandler(self)
        yield
        logger.removeHandler(self)
