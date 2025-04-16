"""Main module for the plugin."""

import logging

from dille.checkers.dataset_api_conflict import DatasetApiConflict


logger = logging.getLogger(__name__)


def register(linter):
    linter.register_checker(DatasetApiConflict(linter))
    logger.info("Successfully registered dille to pylint.")
