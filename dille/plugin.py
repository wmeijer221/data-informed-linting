"""Main module for the plugin."""

import logging

from dille.dataset_api_conflict_checker import DatasetApiConflictChecker


logger = logging.getLogger(__name__)


def register(linter):
    linter.register_checker(DatasetApiConflictChecker(linter))
    logger.info("Successfully registered dille to pylint.")
