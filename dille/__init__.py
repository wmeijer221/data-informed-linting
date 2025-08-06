"""Plugin for the pylint package which allows static code analysis on data science code."""

from __future__ import absolute_import
import logging
import sys

from dille import plugin, config


logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(lineno)d:%(message)s")

logger = logging.getLogger(__name__)

__version__ = "0.6.0"

logger.info(f"Initializing dille v{__version__}")

if sys.version_info < (3,):
    raise DeprecationWarning("Python 2 is not supported.")

register = plugin.register  # pylint: disable=invalid-name

try:
    config.initialize()
except config.AlreadyInitializedError:
    logger.warning("Configuration was already initialized before starting module.")
