import logging
from typing import List, Optional, Dict
import os

from pylint.lint import PyLinter
from pylint.reporters.json_reporter import JSONReporter

from dille import LOG_FORMAT
from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.config_loading import load_config


def analyze(
    paths: List[str],
    dille_only: bool = False,
    verbose: bool = False,
    # TODO: This doesn't really work, as the checker loads a different
    # DatasetApiConflictChecker under the hood, so the config isn't passed.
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
    linter.load_plugin_modules(["dille"])

    if dille_only:
        checker_config = load_config(preloaded_config=config)
        # Instantiate checker to get the dynamically generated message prefixes
        checker = DatasetApiConflictChecker(linter=linter, config=checker_config)
        enable_names = list(checker.msgs.keys())

        linter.disable("all")
        for msg_name in enable_names:
            linter.enable(msg_name)

    # Run the linting process over the paths
    linter.check(paths)

    # reporter.messages is a list of objects containing details of the faults
    return reporter.messages
