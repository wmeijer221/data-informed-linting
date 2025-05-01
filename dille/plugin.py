"""Main module for the plugin."""

import logging

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker


logger = logging.getLogger(__name__)


def register(linter):
    checker = DatasetApiConflictChecker(linter)
    linter.register_checker(checker)
    logger.info("Successfully registered dille to pylint.")
