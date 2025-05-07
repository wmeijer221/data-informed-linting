"""Main module for the plugin."""

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pylint.lint import PyLinter

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker

logger = logging.getLogger(__name__)


def register(linter: "PyLinter") -> None:
    checker = DatasetApiConflictChecker(linter)
    linter.register_checker(checker)
    logger.info("Successfully registered dille to pylint.")
