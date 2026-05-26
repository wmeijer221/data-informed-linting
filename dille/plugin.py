"""Main module for the Pylint plugin."""

import logging
from typing import TYPE_CHECKING, Optional, Any, Mapping

if TYPE_CHECKING:
    from pylint.lint import PyLinter

from dille.base.dataset_api_conflict_checker import DatasetApiConflictChecker
from dille.base.config_loading import load_config

logger = logging.getLogger(__name__)


def register(linter: "PyLinter", preloaded_config: Optional[Mapping[str, Any] ] = None) -> None:
    config = load_config(preloaded_config=preloaded_config)
    checker = DatasetApiConflictChecker(linter=linter, config=config)
    linter.register_checker(checker)
    logger.info("Successfully registered dille to pylint.")
